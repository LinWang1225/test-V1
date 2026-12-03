"""Adopt a new queue entrypoint after its current child worker exits naturally.

Only the old queue parent is stopped. Its generation/scoring child keeps running.
The existing context guard may independently prune a configuration as authorized.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PRIMARY = REPO / 'experiments/factorial_e2e90_20261110'
sys.path.insert(0, str(PRIMARY / 'src'))
from common import atomic

SERVICE = 'kvarn-factorial90-20261110.service'
WRAPPER = PRIMARY / 'operations/run_queue_with_studies.py'


def pid():
    result = subprocess.check_output(['systemctl', '--user', 'show', SERVICE, '-p', 'MainPID', '--value'], text=True)
    return int(result.strip())


def cmdline(process):
    try:
        return Path(f'/proc/{process}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return ''


def children(process):
    path = Path(f'/proc/{process}/task/{process}/children')
    if not path.exists():
        return []
    active = []
    for value in path.read_text().split():
        try:
            state = Path(f'/proc/{value}/status').read_text().split('State:', 1)[1].splitlines()[0].strip()
        except FileNotFoundError:
            continue
        # The stopped parent cannot reap an exited worker until it resumes.
        if not state.startswith('Z'):
            active.append(int(value))
    return active


def resume_old_parent():
    path = ROOT / 'handoff_status.json'
    if path.exists():
        process = json.loads(path.read_text()).get('old_queue_pid')
        if process and str(PRIMARY / 'src/run_queue.py') in cmdline(process):
            os.kill(process, signal.SIGCONT)


def main():
    while True:
        current = pid()
        command = cmdline(current)
        if str(WRAPPER) in command:
            atomic(ROOT / 'handoff_status.json', dict(stage='adopted', pid=current, current_request_interrupted=False))
            return
        if current and str(PRIMARY / 'src/run_queue.py') in command:
            # PID identity checked again after SIGSTOP before any further signal.
            os.kill(current, signal.SIGSTOP)
            while pid() == current and str(PRIMARY / 'src/run_queue.py') in cmdline(current):
                active = children(current)
                atomic(ROOT / 'handoff_status.json', dict(stage='waiting_for_worker_boundary',
                       old_queue_pid=current, running_children=active,
                       current_request_interrupted=False, updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
                if not active:
                    # Deliver termination while stopped, then let it handle the
                    # pending signal. It cannot launch another GPU request.
                    os.kill(current, signal.SIGTERM)
                    os.kill(current, signal.SIGCONT)
                    subprocess.run(['systemctl', '--user', 'restart', SERVICE], check=True)
                    break
                time.sleep(5)
            # A guard restart also adopts the installed systemd override.
        else:
            atomic(ROOT / 'handoff_status.json', dict(stage='waiting_for_service', current_pid=current))
            time.sleep(5)


if __name__ == '__main__':
    if '--resume-on-stop' in sys.argv:
        resume_old_parent()
    else:
        main()
