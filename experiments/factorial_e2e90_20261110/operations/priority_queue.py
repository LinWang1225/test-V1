"""User-selected E1 validation before resuming E0; scheduling only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ('E1_B1_R3_C0_budget3_S0', 'E1_B0_R2_C2_budget3_S0', 'E1_B1_R2_full4')


class PriorityIncomplete(RuntimeError):
    pass


class DeferredE1(RuntimeError):
    pass


def policy(root=ROOT):
    path = Path(root) / 'operations/priority_schedule.json'
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if not value.get('enabled'):
        return None
    if (value.get('authorized_by') != 'user' or tuple(value.get('priority_runs', ())) != SELECTED
            or type(value.get('defer_unselected_e1')) is not bool):
        raise ValueError('Invalid user-authorized E1 validation schedule')
    return value


def ordered_plans(plans, config):
    """Keep every frozen row exactly once and keep the extension last."""
    if config is None:
        return list(plans)
    by_id = {r['run_id']: r for r in plans}
    selected = config['priority_runs']
    if len(by_id) != len(plans) or len(set(selected)) != len(selected):
        raise ValueError('Duplicate plan identity')
    if any(r not in by_id or by_id[r]['phase'] == 'extension' for r in selected):
        raise ValueError('Priority runs must be existing primary/control plans')
    primary = [r for r in plans if r['phase'] != 'extension' and r['run_id'] not in selected]
    e0 = [r for r in primary if r['encoding'] != 'E1']
    e1 = [r for r in primary if r['encoding'] == 'E1']
    extension = [r for r in plans if r['phase'] == 'extension']
    ordered = [by_id[r] for r in selected] + e0 + e1 + extension
    assert len(ordered) == len(plans) and {r['run_id'] for r in ordered} == set(by_id)
    return ordered


def priority_completion(config, root=ROOT):
    """Check formal scores, durable timeouts and exact identities before E0."""
    from common import requests, sha
    from generate import configuration
    from quality_io import fingerprint_for_config, verify_result
    from run_controls import exclusions
    from timeout_control import timeout_records, verify_timeout
    root = Path(root)
    excluded = exclusions(root)
    ready = json.loads((root / 'readiness.json').read_text())
    inputs = requests()
    states = []
    for run in config['priority_runs']:
        if run in excluded:
            states.append(dict(run_id=run, terminal=True, state='excluded', reason=excluded[run]['reason']))
            continue
        method = configuration(run)
        fingerprint = fingerprint_for_config(method, ready)
        timed = {r['index']: (p, r) for p, r in timeout_records(root, run)}
        scored, missing = 0, []
        for row in inputs:
            index = row['index']
            if index in timed:
                verify_timeout(timed[index][1], row, fingerprint, method)
                if timed[index][1].get('run_id') != run:
                    raise ValueError('Timeout run mismatch')
                continue
            path = root / 'results' / run / f'{index:06d}.json'
            score = path.parent / 'scores' / path.name
            if not path.exists() or not score.exists():
                missing.append(index)
                continue
            record, grade = json.loads(path.read_text()), json.loads(score.read_text())
            verify_result(record, row, fingerprint)
            if (grade.get('generation_sha256') != sha(path) or grade.get('grading_status') != 'graded'
                    or grade.get('case_id') != row['case_id'] or grade.get('index') != index
                    or grade.get('dataset') != row['dataset']):
                raise ValueError('Invalid formal score identity')
            scored += 1
        states.append(dict(run_id=run, terminal=not missing, scored=scored, timeouts=len(timed),
                           missing=missing, state='handled_and_scored' if not missing else 'incomplete'))
    return dict(complete=all(s['terminal'] for s in states), configurations=states)


def gate(run_id, config, completion):
    if config is None or run_id in config['priority_runs']:
        return
    if config['defer_unselected_e1'] and run_id.startswith('E1_'):
        raise DeferredE1('Unselected E1 configurations deferred by the user-selected validation scope')
    if not completion['complete']:
        raise PriorityIncomplete('Selected E1 validations must be scored or excluded before resuming E0')


def run_is_complete(run_id, root=ROOT):
    """Reuse formally graded runs without spawning model-verification workers.

    The next actual generator still checks every frozen model/source/asset hash.
    Completion itself requires matching per-case inputs, fingerprints, generation
    hashes, formal grades and timeout identities; a summary marker is insufficient.
    """
    root = Path(root)
    from run_controls import exclusions
    if run_id in exclusions(root):
        return False
    scores = list((root / 'results' / run_id / 'scores').glob('[0-9]*.json'))
    failures = list((root / 'failures' / run_id).glob('[0-9]*.json'))
    if len(scores) + len(failures) < 90:
        return False
    return priority_completion(dict(priority_runs=[run_id]), root)['complete']
