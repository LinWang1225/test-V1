"""User-authorized screening of all quantized configurations."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from timeout_control import valid_timeout, timeout_records
from screening_policy import policy

ROOT = Path(__file__).resolve().parents[1]
SERVICE = 'kvarn-factorial90-20261110.service'


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plans(root):
    with (root / 'run_matrix.csv').open() as stream:
        return list(csv.DictReader(stream))


def is_trigger(record, baseline, row):
    """A genuine context boundary or a separately validated execution timeout."""
    if row['policy'] == 'fp16':
        return False
    return record.get('finish_reason') in ('native_context_limit', 'request_timeout') and is_paired_sample(record, baseline, row)


def is_paired_sample(record, baseline, row):
    """Same valid request; its FP16 result must naturally finish with EOS."""
    if row['policy'] == 'fp16':
        return False
    identity = '_'.join(row[k] for k in ('encoding', 'basis', 'reconstruction'))
    method = record.get('method', {})
    if record.get('run_id') != row['run_id'] or baseline.get('run_id') != 'fp16':
        return False
    expected = dict(identity=identity, controller=row['controller'] or 'C0',
                    budget=2 if row['K_payload_cap'] == '2' else 3,
                    uniform=int(row['K_payload_cap']) if row['policy'] == 'uniform' else None,
                    representation=row.get('representation') or 'S0')
    if method != expected:
        return False
    if record.get('finish_reason') not in ('eos', 'native_context_limit', 'request_timeout') or baseline.get('finish_reason') != 'eos':
        return False
    if record.get('finish_reason') == 'request_timeout' and not valid_timeout(record):
        return False
    for value in (record, baseline):
        if value.get('input_truncated') is not False or value.get('artificial_output_limit') is not None:
            return False
        if value.get('native_context_length') != 40960 or value.get('generated_tokens') != len(value.get('generated_ids', [])):
            return False
    if record.get('finish_reason') == 'native_context_limit' and record['input_tokens'] + record['generated_tokens'] != 40960:
        return False
    keys = ('index', 'case_id', 'input_tokens', 'input_ids_sha256', 'sampling_seed', 'generation_config')
    return all(key in record and key in baseline and record[key] == baseline[key] for key in keys)


def samples(root, row):
    """Return distinct eligible attempts and cap-equivalent abnormal cases."""
    paired, abnormal = [], []
    candidates = [(p, None) for p in sorted((root / 'results' / row['run_id']).glob('[0-9]*.json'))]
    candidates += timeout_records(root, row['run_id'])
    seen = set()
    for path, record in sorted(candidates, key=lambda item: item[0].name):
        record = read(path) if record is None else record
        if record['index'] in seen:
            raise ValueError('Duplicate screening sample')
        seen.add(record['index'])
        baseline = root / 'results/fp16' / path.name
        if not baseline.exists():
            continue
        reference = read(baseline)
        if not is_paired_sample(record, reference, row):
            continue
        paired.append((path, record))
        if is_trigger(record, reference, row):
            abnormal.append((path, record))
    return paired, abnormal


def trigger_for(root, row):
    if row['policy'] == 'fp16':
        return None
    config = policy(root)
    paired, abnormal = samples(root, row)
    if len(abnormal) < config['prune_at_abnormal_cases']:
        return None
    path, record = abnormal[-1]
    baseline = root / 'results/fp16' / path.name
    return dict(row=row, case_id=record['case_id'], index=record['index'],
                record=str(path.relative_to(root)), record_sha256=file_sha(path),
                baseline=str(baseline.relative_to(root)), baseline_sha256=file_sha(baseline),
                generated_tokens=record['generated_tokens'], native_context_length=40960,
                paired_cases=len(paired), context_limit_cases=len(abnormal),
                context_limit_rate=len(abnormal) / len(paired),
                actual_context_limit_cases=sum(r['finish_reason'] == 'native_context_limit' for _, r in abnormal),
                timeout_cases=sum(r['finish_reason'] == 'request_timeout' for _, r in abnormal),
                screen_equivalent_cases=len(abnormal), screening_mode=config['screening_mode'],
                threshold_cases=config['prune_at_abnormal_cases'],
                policy_sha256=file_sha(root / 'operations/context_limit_policy.json'))


def find_trigger(root):
    excluded = read(root / 'run_controls.json')['excluded_runs']
    for row in plans(root):
        if row['run_id'] not in excluded:
            trigger = trigger_for(root, row)
            if trigger:
                return trigger
    return None


def apply_exclusions(root, trigger):
    """Called only with the queue stopped. Preserve all existing generations."""
    row = trigger['row']
    record, baseline = root / trigger['record'], root / trigger['baseline']
    assert file_sha(record) == trigger['record_sha256']
    assert file_sha(baseline) == trigger['baseline_sha256']
    assert is_trigger(read(record), read(baseline), row)
    # Re-evaluate under the current policy, including previously pending decisions.
    trigger = trigger_for(root, row)
    if trigger is None:
        raise ValueError('Configuration no longer meets the current screening threshold')
    columns = ('encoding', 'basis', 'reconstruction')
    full4 = (row['policy'] == 'uniform' and row['K_payload_cap'] == '4' and row['V_payload_cap'] == '4')
    family = ([p for p in plans(root) if all(p[k] == row[k] for k in columns)] if full4 else [row])
    assert len(family) == (11 if full4 else 1)
    assert trigger['screen_equivalent_cases'] >= policy(root)['prune_at_abnormal_cases']
    controls = read(root / 'run_controls.json')
    entries, counts = {}, {}
    now = stamp()
    identity = '_'.join(row[k] for k in columns)
    reason = (f'User-authorized early screening: {trigger["context_limit_cases"]}/{trigger["paired_cases"]} '
              f'paired requests of {row["run_id"]} ({trigger["context_limit_rate"]:.1%}) '
              f'reached the context limit or timed out at 7200 seconds '
              f'({trigger.get("actual_context_limit_cases", trigger["context_limit_cases"])} real caps, '
              f'{trigger.get("timeout_cases", 0)} timeouts); threshold '
              f'is {trigger["threshold_cases"]} abnormal cases, independent of rate or sample count. Latest: '
              f'{trigger["case_id"]}; paired FP16 finished EOS. '
              + ('Prune same E/B/R family; preserve evidence.' if full4 else 'Prune only this configuration; preserve evidence.'))
    for plan in family:
        run = plan['run_id']
        existing = controls['excluded_runs'].get(run)
        if existing and not existing.get('authorization_policy'):
            continue  # Explicit manual exclusions take precedence over automatic screening.
        directory = root / 'results' / run
        count = len(list(directory.glob('[0-9]*.json')))
        counts[run] = count
        entries[run] = dict(status='user_skipped', authorized_by='user', reason=reason,
                            requested_at=now, authorization_policy='operations/context_limit_policy.json',
                            completed_cases_preserved=count, exclude_from_main_comparison=True,
                            timeout_cases_preserved=len(timeout_records(root, run)),
                            preserve_completed_results=True, pruned_combination=identity,
                            trigger_run_id=row['run_id'], trigger_case_id=trigger['case_id'],
                            screening_mode=trigger['screening_mode'], threshold_cases=trigger['threshold_cases'],
                            exclusion_scope='E_B_R_family' if full4 else 'single_configuration')
    controls['excluded_runs'].update(entries)
    atomic(root / 'run_controls.json', controls)
    for run, entry in entries.items():
        directory = root / 'results' / run
        marker = dict(entry, run_id=run, complete=False, generated_cases=counts[run], expected_cases=90,
                      scored_cases=len(list((directory / 'scores').glob('[0-9]*.json'))))
        atomic(root / 'skipped_runs' / f'{run}.json', marker)
        if directory.exists():
            atomic(directory / 'run_status.json', marker)
    active = [p for p in plans(root) if p['run_id'] not in controls['excluded_runs']]
    decision = dict(status='applied', timestamp=now, trigger=trigger, reason=reason,
                    exclusion_scope='E_B_R_family' if full4 else 'single_configuration',
                    excluded_run_ids=list(entries), preserved_completed_cases=counts,
                    active_primary_configurations=sum(p['phase'] != 'extension' for p in active),
                    active_extension_configurations=sum(p['phase'] == 'extension' for p in active),
                    scientific_parameters_changed=False,
                    execution_deadline_policy='operations/timeout_policy.json',
                    policy_sha256=file_sha(root / 'operations/context_limit_policy.json'),
                    guard_source_sha256=file_sha(Path(__file__)))
    decision_id = identity if full4 else row['run_id']
    destination = root / 'control_decisions' / f'automatic_prune_{decision_id}.json'
    if destination.exists():
        previous = read(destination)
        archive = root / 'control_decisions/history' / f'{destination.stem}_{file_sha(destination)[:16]}.json'
        atomic(archive, previous)
    atomic(destination, decision)
    return decision


def service(action):
    return subprocess.run(['systemctl', '--user', action, SERVICE], check=action != 'is-active',
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=90)


def main():
    folder = ROOT / 'operations'
    lock = (folder / 'guard.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_file = folder / 'guard_state.json'
    while True:
        config = policy(ROOT)
        state = read(state_file) if state_file.exists() else {}
        if not config.get('enabled'):
            atomic(folder / 'guard_status.json', dict(stage='disabled', updated=stamp()))
            time.sleep(10)
            continue
        pending = state.get('pending_trigger')
        running = service('is-active').returncode == 0
        if pending:
            excluded = read(ROOT / 'run_controls.json')['excluded_runs']
            trigger = None if pending['row']['run_id'] in excluded else trigger_for(ROOT, pending['row'])
            if trigger is None:
                atomic(state_file, dict(state, pending_trigger=None, state='watching', updated=stamp(),
                                        pending_discarded_reason='Revalidated against current screening policy'))
                if not running and state.get('state') == 'pruning':
                    service('start')
                    running = True
        else:
            trigger = find_trigger(ROOT) if running else None
        if trigger:
            atomic(state_file, dict(pending_trigger=trigger, state='pruning', updated=stamp()))
            service('stop')
            decision = apply_exclusions(ROOT, trigger)
            service('start')
            atomic(state_file, dict(pending_trigger=None, state='watching', updated=stamp(),
                                    last_decision=decision))
            print(json.dumps(decision, ensure_ascii=False), flush=True)
        atomic(folder / 'guard_status.json', dict(stage='watching' if running or trigger else 'queue_inactive',
               updated=stamp(), policy=config, pending_trigger=None))
        time.sleep(10)


if __name__ == '__main__':
    main()
