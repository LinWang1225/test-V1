"""Control-plane wrapper; preserve the frozen primary runner and result identities."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
STUDY = REPO / 'experiments/c3_stability_20261117'
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha
import run_queue
from timeout_control import TIMEOUT_EXIT, install_completion, timeout_records
from queue_scope import effective_through
import priority_queue


def read(path):
    return json.loads(path.read_text())


def ready_for_study(run_id):
    schedule = read(STUDY / 'schedule.json')
    if not schedule['enabled'] or run_id == schedule['after_configuration']:
        return False
    state_path = STUDY / 'queue_state.json'
    if state_path.exists() and read(state_path)['stage'] in ('finished', 'failed'):
        return False
    excluded = read(ROOT / 'run_controls.json')['excluded_runs']
    if schedule['after_configuration'] in excluded:
        return True
    path = ROOT / 'results' / schedule['after_configuration'] / 'scoring_status.json'
    return path.exists() and read(path).get('complete') is True


def execute_study(resume_run):
    lock = (STUDY / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    schedule = read(STUDY / 'schedule.json')
    manifest = read(STUDY / 'manifest.json')
    assert schedule['manifest_fingerprint'] == manifest['fingerprint']
    assert read(STUDY / 'cpu_validation.json')['passed']
    previous_queue = read(ROOT / 'queue_status.json')
    state = dict(stage='running', resume_configuration=resume_run,
                 manifest_fingerprint=manifest['fingerprint'], pid=os.getpid())
    atomic(STUDY / 'queue_state.json', state)
    atomic(ROOT / 'queue_status.json', dict(stage='supplemental_c3_stability',
           configuration='c3_stability_20261117', resume_configuration=resume_run,
           extension_started=False, pid=os.getpid(), study_status=str(STUDY / 'status.json')))
    logs = STUDY / 'logs'
    logs.mkdir(exist_ok=True)
    try:
        for command, python in [('run', REPO / '.venv/bin/python'), ('score', REPO / '.venv-eval/bin/python')]:
            with (logs / (command + '.log')).open('a') as stream:
                for attempt in range(121):
                    before = sum(len(timeout_records(STUDY, arm)) for arm in ('raw', 'ess_k', 'ess_kv', 'constant_kv'))
                    process = subprocess.run([str(python), str(ROOT / 'operations/study_with_timeout.py'), command],
                        cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1'))
                    if process.returncode != TIMEOUT_EXIT:
                        break
                    after = sum(len(timeout_records(STUDY, arm)) for arm in ('raw', 'ess_k', 'ess_kv', 'constant_kv'))
                    if after <= before:
                        raise RuntimeError('C3 timeout exit without new durable evidence')
            if process.returncode:
                raise RuntimeError(f'C3 study {command} exited {process.returncode}; see {logs}')
        state.update(stage='finished', finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                     report=str(STUDY / 'report.json'))
    except Exception as error:
        state.update(stage='failed', error=repr(error), primary_queue_continues=True)
        print(state, flush=True)
    finally:
        atomic(STUDY / 'queue_state.json', state)
        atomic(ROOT / 'queue_status.json', dict(previous_queue, supplemental_study_state=state['stage']))
        lock.close()


original_worker = run_queue.run_worker
original_matrix = run_queue.matrix
priority_config = None
priority_verified = False
reused_runs = set()


def worker(command, log, run_id):
    global priority_verified
    if str(ROOT / 'src/generate.py') in command:
        selected = priority_config and run_id in priority_config['priority_runs']
        if priority_config and not selected:
            completion = dict(complete=True) if priority_verified else priority_queue.priority_completion(priority_config)
            atomic(ROOT / 'operations/priority_status.json', dict(
                stage='resuming_e0' if completion['complete'] else 'priority_incomplete',
                next_configuration=run_id, completion=completion,
                priority_runs=priority_config['priority_runs'], updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
            priority_queue.gate(run_id, priority_config, completion)
            priority_verified = True
        # The selected E1 validation batch precedes supplemental C3 work.
        if not selected and ready_for_study(run_id):
            execute_study(run_id)
    if run_id in reused_runs or priority_queue.run_is_complete(run_id):
        reused_runs.add(run_id)
        atomic(ROOT / 'operations/completed_run_reuse.json', dict(
            verified_run_ids=sorted(reused_runs),
            next_worker_requires_frozen_identity_validation=True,
            updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
        return 0
    command = [str(ROOT / 'operations/generate_with_timeout.py')
               if part == str(ROOT / 'src/generate.py') else part for part in command]
    # A timeout is an expected terminal case, not one of the six crash retries.
    for attempt in range(91):
        before = len(timeout_records(ROOT, run_id))
        code = original_worker(command, log, run_id)
        if code != TIMEOUT_EXIT:
            return code
        after = len(timeout_records(ROOT, run_id))
        if after <= before:
            raise RuntimeError('Timeout exit without new durable evidence')
    raise RuntimeError('More timeout restarts than planned cases')


def main():
    global priority_config
    parser = argparse.ArgumentParser()
    parser.add_argument('--through', choices=('primary', 'extension'), default='primary')
    requested = parser.parse_args().through
    through = effective_through(requested, ROOT)
    atomic(ROOT / 'operations/queue_scope_status.json', dict(
        requested_through=requested, effective_through=through, budget2_deferred=through == 'primary',
        pid=os.getpid(), updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    sys.argv = [sys.argv[0], '--through', through]
    install_completion()
    priority_config = priority_queue.policy(ROOT)
    if priority_config:
        run_queue.matrix = lambda: priority_queue.ordered_plans(original_matrix(), priority_config)
        atomic(ROOT / 'operations/priority_status.json', dict(
            stage='running_selected_e1', priority_runs=priority_config['priority_runs'],
            resume_configuration=priority_config['resume_configuration'],
            deferred_unselected_e1=priority_config['defer_unselected_e1'],
            updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    run_queue.run_worker = worker
    try:
        run_queue.main()
    except (priority_queue.PriorityIncomplete, priority_queue.DeferredE1) as error:
        previous = read(ROOT / 'queue_status.json')
        scope_end = isinstance(error, priority_queue.DeferredE1)
        completion = run_queue.primary_completion()
        missing = [r for r in completion['missing'] if r['run_id'].startswith('E0_')
                   or r['run_id'] in priority_config['priority_runs']]
        scope_complete = scope_end and not missing and not previous.get('failed_workers')
        stage = ('selected_e1_and_e0_finished' if scope_complete else
                 'selected_e1_and_e0_incomplete' if scope_end else 'priority_e1_incomplete')
        state = dict(stage=stage, reason=str(error), extension_started=False,
                     scope_complete=scope_complete, missing_in_scope=missing,
                     priority_runs=priority_config['priority_runs'],
                     deferred_unselected_e1=True, failed_workers=previous.get('failed_workers', []),
                     updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        atomic(ROOT / 'operations/priority_status.json', state)
        atomic(ROOT / 'queue_status.json', state)
        print(state, flush=True)


if __name__ == '__main__':
    main()
