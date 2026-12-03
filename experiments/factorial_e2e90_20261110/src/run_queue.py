"""Resumable staged queue: primary 3-bit and controls, then gated 2-bit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from common import ROOT, REPO, requests, atomic, status
from phase_order import matrix, require_allowed, primary_completion
from run_controls import exclusions


def run_worker(command, log, run_id):
    with log.open('a') as stream:
        process = subprocess.Popen(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                                            OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4'))
        last_update, previous_stamp = time.monotonic(), None
        while process.poll() is None:
            try:
                current = (ROOT / 'status.json').stat().st_mtime_ns
            except FileNotFoundError:
                current = None
            if current != previous_stamp:
                last_update, previous_stamp = time.monotonic(), current
            if time.monotonic() - last_update > 1800:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                atomic(ROOT / 'queue_worker_error.json', dict(run_id=run_id, reason='No initialization/generation progress for 1800 seconds; no total generation time cap', command=command))
                return 124
            time.sleep(5)
        return process.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--through', choices=['primary', 'extension'], default='extension')
    args = parser.parse_args()
    lock = (ROOT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    python, evaluator = REPO / '.venv/bin/python', REPO / '.venv-eval/bin/python'
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    rows = matrix()
    primary = [r for r in rows if r['phase'] != 'extension']
    extension = [r for r in rows if r['phase'] == 'extension']
    assert len(primary) == 145 and len(extension) == 120
    failed_workers = []
    for stage, plans in [('primary', primary), ('extension', extension)]:
        planned_count = len(plans)
        skipped = exclusions(ROOT)
        plans = [plan for plan in plans if plan['run_id'] not in skipped]
        if stage == 'extension':
            if args.through == 'primary':
                break
            completion = primary_completion()
            if not completion['complete']:
                atomic(ROOT / 'queue_status.json', dict(stage='primary_incomplete', extension_started=False,
                       completion=completion, failed_workers=failed_workers))
                return
        for position, plan in enumerate(plans):
            run_id = plan['run_id']
            if run_id in exclusions(ROOT):
                continue
            require_allowed(run_id)
            atomic(ROOT / 'queue_status.json', dict(stage=stage, configuration=run_id,
                   position=position + 1, configurations_in_stage=len(plans), extension_started=stage == 'extension',
                   planned_configurations_in_stage=planned_count, user_excluded_runs=list(exclusions(ROOT)),
                   pid=os.getpid(), failed_workers=failed_workers))
            # A failed request is a separate record. A fresh worker skips it
            # and continues the rest; no failed record is graded as success.
            for attempt in range(6):
                before = len(list((ROOT / 'failures' / run_id).glob('*.json')))
                code = run_worker([str(python), str(ROOT / 'src/generate.py'), '--run-id', run_id],
                                  logs / f'{run_id}.generation.log', run_id)
                if code == 0:
                    break
                after = len(list((ROOT / 'failures' / run_id).glob('*.json')))
                if after <= before:
                    failed_workers.append(dict(run_id=run_id, exit_code=code, phase='initialization_or_runtime', attempt=attempt + 1))
                    break
            code = run_worker([str(evaluator), str(ROOT / 'src/score.py'), '--run-id', run_id],
                              logs / f'{run_id}.scoring.log', run_id)
            if code:
                failed_workers.append(dict(run_id=run_id, exit_code=code, phase='scoring'))
    completion = primary_completion()
    atomic(ROOT / 'queue_status.json', dict(stage='finished' if not failed_workers else 'finished_with_failures',
           primary_complete=completion['complete'], through=args.through, failed_workers=failed_workers))


if __name__ == '__main__':
    main()
