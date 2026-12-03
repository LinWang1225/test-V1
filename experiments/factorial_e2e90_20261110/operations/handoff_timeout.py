"""One-time adoption of an already over-budget legacy worker, with log evidence."""
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, GENERATION, requests, sha
from generate import configuration
from quality_io import run_identity
from timeout_control import policy, read, verify_timeout


def main():
    checkpoint = read(ROOT / 'checkpoint.json')
    progress = read(ROOT / 'status.json')
    assert checkpoint['state'] == 'request_active'
    assert progress['stage'] == 'graph_live_generation'
    assert progress['case_id'] == checkpoint['case_id']
    run, index, pid = checkpoint['run_id'], checkpoint['index'], progress['pid']
    command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert str(ROOT / 'src/generate.py').encode() in command
    assert run.encode() in command
    row = requests()[index]
    method = configuration(run)
    assert method['identity'] is not None
    fingerprint = run_identity(method)
    assert checkpoint['run_fingerprint'] == fingerprint
    assert checkpoint['input_ids_sha256'] == row['input_ids_sha256']
    log = ROOT / 'logs' / f'{run}.generation.log'
    events = []
    for line in log.read_text().splitlines():
        try:
            entry = json.loads(line)
        except (ValueError, TypeError):
            continue
        if (isinstance(entry, dict) and entry.get('pid') == pid
                and entry.get('case_id') == row['case_id']
                and entry.get('stage') == 'graph_live_generation'):
            events.append(entry)
    assert events
    parse = lambda e: datetime.datetime.strptime(e['updated'], '%Y-%m-%d %H:%M:%S')
    elapsed = (parse(events[-1]) - parse(events[0])).total_seconds()
    assert elapsed >= policy()['request_timeout_seconds']
    # Everything above is read-only; stop only after request and duration are proven.
    subprocess.run(['systemctl', '--user', 'stop', 'kvarn-factorial90-20261110.service'], check=True, timeout=90)
    stamp = datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    evidence_path = ROOT / 'operations' / f'timeout_handoff_{stamp}.json'
    atomic(evidence_path, dict(checkpoint=checkpoint, progress_snapshot=progress,
           progress_events=events, legacy_log_sha256=sha(log),
           request_execution_lower_bound_seconds=elapsed,
           worker_command=[p.decode() for p in command if p],
           partial_output_available=False,
           reason='Legacy worker persisted progress only; no intermediate token IDs/text were available'))
    result = ROOT / 'results' / run / f'{index:06d}.json'
    if result.exists():
        print(dict(status='completed_before_handoff', result=str(result), evidence=str(evidence_path)))
        return
    assert read(ROOT / 'checkpoint.json') == checkpoint
    failure = ROOT / 'failures' / run / result.name
    assert not failure.exists(), 'Preserve an existing failure; do not overwrite it'
    value = dict(index=index, case_id=row['case_id'], dataset=row['dataset'],
        input_tokens=row['input_tokens'], input_ids_sha256=row['input_ids_sha256'],
        sampling_seed=row['sampling_seed'], generation_config=GENERATION,
        method=method, run_id=run, run_fingerprint=fingerprint,
        generated_ids=[], generated_tokens=0, partial_output_available=False,
        observed_generated_tokens=events[-1]['generated_tokens'],
        partial_output_capture_reason='Legacy worker emitted token counts only; zero captured IDs is not zero generated tokens',
        status='timed_out', finish_reason='request_timeout', natural_completion=False,
        input_truncated=False, artificial_output_limit=None, native_context_length=40960,
        elapsed_seconds=elapsed, elapsed_is_proven_lower_bound=True,
        request_timeout_seconds=7200, timeout_policy_sha256=policy()['sha256'],
        excluded_from_successful_results=True, action='Skip durably; continue in fresh deadline-enabled worker',
        legacy_handoff_evidence=str(evidence_path), legacy_handoff_evidence_sha256=sha(evidence_path))
    verify_timeout(value, row, fingerprint, method)
    atomic(failure, value)
    atomic(ROOT / 'checkpoint.json', dict(checkpoint, state='request_timed_out', elapsed_seconds=elapsed))
    print(dict(status='legacy_request_timed_out', run_id=run, case_id=row['case_id'],
               execution_lower_bound_seconds=elapsed, observed_generated_tokens=value['observed_generated_tokens'],
               partial_output_available=False, evidence=str(evidence_path)), flush=True)


if __name__ == '__main__':
    main()
