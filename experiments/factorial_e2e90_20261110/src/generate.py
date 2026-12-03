"""One formal configuration, only after readiness validation; resumable."""
import argparse
import csv
import json
from common import ROOT, requests, gpu_lock, atomic, status, sha
from quality_io import run_identity, verify_result
from phase_order import require_allowed


def configuration(run_id):
    with (ROOT / 'run_matrix.csv').open() as stream:
        matches = [row for row in csv.DictReader(stream) if row['run_id'] == run_id]
    if len(matches) != 1:
        raise ValueError('Unknown configuration')
    row = matches[0]
    if row['policy'] == 'fp16':
        return dict(identity=None, controller='C0', budget=3, uniform=None, representation='S0')
    uniform = int(row['K_payload_cap']) if row['policy'] == 'uniform' else None
    return dict(identity=f"{row['encoding']}_{row['basis']}_{row['reconstruction']}",
                controller=row['controller'] or 'C0', budget=2 if row['K_payload_cap'] == '2' else 3,
                uniform=uniform, representation='S0')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    config = configuration(args.run_id)
    require_allowed(args.run_id)
    fingerprint = run_identity(config)
    rows = requests()
    folder = ROOT / 'results' / args.run_id
    pending = []
    for row in rows:
        result = folder / f"{row['index']:06d}.json"
        failure = ROOT / 'failures' / args.run_id / result.name
        if result.exists():
            verify_result(json.loads(result.read_text()), row, fingerprint)
        elif failure.exists():
            failed = json.loads(failure.read_text())
            assert failed['run_fingerprint'] == fingerprint and failed['input_ids_sha256'] == row['input_ids_sha256']
        else:
            pending.append(row)
    if not pending:
        status('formal_configuration_has_no_pending_cases', run=args.run_id)
        return
    lock = gpu_lock()
    from graph_runner import Runner
    runner = Runner()
    runner.configure(**config, diagnostics=True)
    try:
        for row in pending:
            atomic(ROOT / 'checkpoint.json', dict(run_id=args.run_id, index=row['index'], case_id=row['case_id'],
                                                 input_ids_sha256=row['input_ids_sha256'], run_fingerprint=fingerprint,
                                                 state='request_active'))
            status('formal_request_start', run=args.run_id, index=row['index'], case_id=row['case_id'])
            try:
                result = runner.generate(row)
                result.update(run_id=args.run_id, run_fingerprint=fingerprint)
                verify_result(result, row, fingerprint)
            except BaseException as exc:
                atomic(ROOT / 'failures' / args.run_id / f"{row['index']:06d}.json",
                       dict(run_id=args.run_id, run_fingerprint=fingerprint, index=row['index'], case_id=row['case_id'],
                            input_ids_sha256=row['input_ids_sha256'], sampling_seed=row['sampling_seed'],
                            status='failed', error=repr(exc), excluded_from_successful_results=True,
                            action='Restart in a fresh worker; retained as missing until explicitly retried'))
                raise
            atomic(folder / f"{row['index']:06d}.json", result)
            atomic(ROOT / 'checkpoint.json', dict(run_id=args.run_id, index=row['index'], state='request_complete',
                                                 run_fingerprint=fingerprint))
            status('formal_request_complete', run=args.run_id, index=row['index'], generated_tokens=result['generated_tokens'])
    finally:
        runner.close()
        lock.close()


if __name__ == '__main__':
    main()
