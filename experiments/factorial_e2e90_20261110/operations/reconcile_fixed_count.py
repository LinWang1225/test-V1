"""Reconcile historical automatic exclusions against the authorized fixed count.

Run --apply only while the queue and context guard are stopped. Generations,
timeouts, scores, frozen sources and original decision files are never edited.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import context_limit_guard as guard
from screening_policy import policy


def manual_cancellations(root):
    """A later global cancellation also covers runs already excluded at the time."""
    cancelled = {}
    for path in sorted((root / 'control_decisions').glob('manual_skip_*.json')):
        if path.name.endswith('.before.json'):
            continue
        decision = guard.read(path)
        if decision.get('authorized_by') != 'user' or decision.get('status') != 'applied':
            continue
        for run in decision.get('target_run_ids', []):
            cancelled[run] = decision
    return cancelled


def review_primary(root=ROOT):
    root = Path(root)
    source = root / 'run_controls.json'
    controls = guard.read(source)
    revised = copy.deepcopy(controls)
    config = policy(root)
    threshold = config['prune_at_abnormal_cases']
    matrix = {r['run_id']: r for r in guard.plans(root)}
    manual = manual_cancellations(root)
    counts, restored, retained, converted = {}, {}, {}, {}
    for run, entry in controls['excluded_runs'].items():
        if entry.get('authorization_policy') != 'operations/context_limit_policy.json':
            continue
        if run in manual:
            decision = manual[run]
            replacement = dict(status='user_skipped', authorized_by='user',
                user_instruction=decision['user_instruction'], reason=decision['reason'],
                requested_at=decision['timestamp'], exclusion_scope=decision['exclusion_scope'],
                completed_cases_preserved=entry.get('completed_cases_preserved', 0),
                exclude_from_main_comparison=True, preserve_completed_results=True)
            revised['excluded_runs'][run] = replacement
            converted[run] = dict(previous_exclusion=entry, manual_exclusion=replacement)
            continue
        origin = entry['trigger_run_id']
        if origin not in counts:
            paired, abnormal = guard.samples(root, matrix[origin])
            counts[origin] = dict(paired_cases=len(paired), abnormal_cases=len(abnormal),
                actual_context_limit_cases=sum(r['finish_reason'] == 'native_context_limit' for _, r in abnormal),
                timeout_cases=sum(r['finish_reason'] == 'request_timeout' for _, r in abnormal))
        if counts[origin]['abnormal_cases'] < threshold:
            restored[run] = entry
            del revised['excluded_runs'][run]
        else:
            retained[run] = origin
            count = counts[origin]
            revised['excluded_runs'][run].update(
                historical_exclusion_reason=entry.get('historical_exclusion_reason', entry['reason']),
                screening_mode=config['screening_mode'], threshold_cases=threshold,
                revalidated_counts=count,
                reason=(f'Fixed-count screening revalidation: {origin} has {count["abnormal_cases"]} '
                        f'eligible abnormal cases ({count["actual_context_limit_cases"]} real caps, '
                        f'{count["timeout_cases"]} timeouts), meeting the threshold of {threshold}. '
                        'Preserve the original exclusion scope and all evidence.'))
    return dict(policy_sha256=guard.file_sha(root / 'operations/context_limit_policy.json'),
                controls_before_sha256=guard.file_sha(source), threshold_cases=threshold,
                restored=restored, retained_automatic=retained, manual_cancellations_preserved=converted,
                trigger_counts=counts, revised_controls=revised)


def apply_primary(review, root=ROOT):
    root = Path(root)
    assert guard.file_sha(root / 'run_controls.json') == review['controls_before_sha256']
    assert guard.file_sha(root / 'operations/context_limit_policy.json') == review['policy_sha256']
    now = guard.stamp()
    guard.atomic(root / 'run_controls.json', review['revised_controls'])
    for run, old in review['restored'].items():
        directory = root / 'results' / run
        marker = dict(status='restored_after_screening_policy_change', run_id=run,
            complete=False, exclude_from_main_comparison=False, restored_at=now,
            reason='Automatic exclusion does not meet the current fixed abnormal-case threshold',
            threshold_cases=review['threshold_cases'], previous_exclusion=old,
            generated_cases=len(list(directory.glob('[0-9]*.json'))),
            scored_cases=len(list((directory / 'scores').glob('[0-9]*.json'))),
            preserve_completed_results=True, expected_cases=90)
        guard.atomic(root / 'skipped_runs' / f'{run}.json', marker)
        if directory.exists():
            guard.atomic(directory / 'run_status.json', marker)
    for run, value in review['manual_cancellations_preserved'].items():
        marker = dict(value['manual_exclusion'], run_id=run, complete=False,
                      previous_automatic_exclusion=value['previous_exclusion'])
        guard.atomic(root / 'skipped_runs' / f'{run}.json', marker)
        directory = root / 'results' / run
        if directory.exists():
            guard.atomic(directory / 'run_status.json', marker)
    for run in review['retained_automatic']:
        directory = root / 'results' / run
        marker = dict(review['revised_controls']['excluded_runs'][run], run_id=run,
                      complete=False, revalidated_at=now,
                      generated_cases=len(list(directory.glob('[0-9]*.json'))),
                      scored_cases=len(list((directory / 'scores').glob('[0-9]*.json'))))
        guard.atomic(root / 'skipped_runs' / f'{run}.json', marker)
        if directory.exists():
            guard.atomic(directory / 'run_status.json', marker)
    state_path = root / 'operations/guard_state.json'
    previous = guard.read(state_path) if state_path.exists() else {}
    guard.atomic(state_path, dict(previous, pending_trigger=None, state='watching', updated=now,
                                  screening_policy_sha256=review['policy_sha256']))


def review_study():
    import study_with_timeout as study
    manifest = study.check_manifest()
    states = [study.arm_state(arm, study.requests()[:30], manifest) for arm in study.ARMS]
    return dict(states=states, pending_arms=[s['arm'] for s in states if s['status'] == 'pending'],
                root=str(study.ROOT), manifest_fingerprint=manifest['fingerprint'])


def apply_study(review):
    root = Path(review['root'])
    pending = review['pending_arms']
    guard.atomic(root / 'generation_status.json', dict(stage='pending_policy_revision' if pending else 'finished',
                  arms=review['states'], screening_policy='fixed_abnormal_case_count'))
    state = guard.read(root / 'queue_state.json')
    if pending:
        state.update(stage='pending_policy_revision', pending_arms=pending,
                     reason='Resume study arms below the revised fixed abnormal-case threshold')
    state['screening_policy_revised_at'] = guard.stamp()
    guard.atomic(root / 'queue_state.json', state)
    report_path = root / 'report.json'
    if report_path.exists():
        report = guard.read(report_path)
        report.update(states=review['states'], screening_policy='fixed_abnormal_case_count',
                      threshold_cases=policy()['prune_at_abnormal_cases'],
                      screening_policy_revised_at=guard.stamp())
        guard.atomic(report_path, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    review = review_primary()
    study = review_study()
    if args.apply:
        import subprocess
        for service in (guard.SERVICE, 'kvarn-factorial90-context-guard-20261111.service'):
            result = subprocess.run(['systemctl', '--user', 'is-active', service], capture_output=True, text=True)
            if result.returncode == 0:
                raise RuntimeError('Stop the queue and guard before applying reconciliation')
        apply_primary(review)
        apply_study(study)
        destination = ROOT / 'control_decisions' / ('fixed_count_reconciliation_' + guard.stamp().replace(':', '') + '.json')
        guard.atomic(destination, dict(status='applied', timestamp=guard.stamp(), primary=review, study=study))
    print(json.dumps(dict(status='applied' if args.apply else 'review',
        restored_run_ids=list(review['restored']), restored_configurations=len(review['restored']),
        retained_automatic_configurations=len(review['retained_automatic']),
        manual_cancellations_preserved=list(review['manual_cancellations_preserved']),
        trigger_counts=review['trigger_counts'], study_pending_arms=study['pending_arms']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
