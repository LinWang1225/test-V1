"""Run the frozen primary generator with an independent execution deadline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, status
from timeout_control import (RequestTimedOut, TIMEOUT_EXIT, install_completion,
                             install_runner, timeout_records, verify_timeout)


def main():
    import generate
    from quality_io import run_identity
    parser = generate.argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    method = generate.configuration(args.run_id)
    fingerprint = run_identity(method)
    rows = {r['index']: r for r in generate.requests()}
    for _, record in timeout_records(ROOT, args.run_id):
        assert record['run_id'] == args.run_id
        verify_timeout(record, rows[record['index']], fingerprint, method)
    install_completion()
    generate.require_allowed(args.run_id)
    pending = []
    folder = ROOT / 'results' / args.run_id
    from timeout_control import read
    for row in rows.values():
        path = folder / f"{row['index']:06d}.json"
        failure = ROOT / 'failures' / args.run_id / path.name
        if path.exists():
            generate.verify_result(read(path), row, fingerprint)
        elif failure.exists():
            failed = read(failure)
            assert failed['run_fingerprint'] == fingerprint and failed['input_ids_sha256'] == row['input_ids_sha256']
        else:
            pending.append(row)
    if not pending:
        status('formal_configuration_has_no_pending_cases', run=args.run_id)
        return 0
    lock = generate.gpu_lock()
    runner = None
    try:
        install_runner()
        from graph_runner import Runner
        runner = Runner()
        runner.configure(**method, diagnostics=True)
        for row in pending:
            failure = ROOT / 'failures' / args.run_id / f"{row['index']:06d}.json"
            atomic(ROOT / 'checkpoint.json', dict(run_id=args.run_id, index=row['index'],
                   case_id=row['case_id'], input_ids_sha256=row['input_ids_sha256'],
                   run_fingerprint=fingerprint, state='request_active'))
            status('formal_request_start', run=args.run_id, index=row['index'], case_id=row['case_id'],
                   request_timeout_seconds=7200 if method['identity'] else None)
            try:
                result = runner.generate(row)
                result.update(run_id=args.run_id, run_fingerprint=fingerprint)
                generate.verify_result(result, row, fingerprint)
            except RequestTimedOut as error:
                record = dict(error.record, run_id=args.run_id, run_fingerprint=fingerprint)
                verify_timeout(record, row, fingerprint, method)
                # Persist before shutdown: even interruption cannot turn this into a retry.
                atomic(failure, record)
                atomic(ROOT / 'checkpoint.json', dict(run_id=args.run_id, index=row['index'],
                       case_id=row['case_id'], state='request_timed_out', run_fingerprint=fingerprint,
                       elapsed_seconds=record['elapsed_seconds']))
                status('formal_request_timed_out', run=args.run_id, index=row['index'],
                       case_id=row['case_id'], elapsed_seconds=record['elapsed_seconds'],
                       generated_tokens=record['generated_tokens'], request_timeout_seconds=7200)
                return TIMEOUT_EXIT
            except BaseException as exc:
                atomic(failure, dict(run_id=args.run_id, run_fingerprint=fingerprint,
                       index=row['index'], case_id=row['case_id'], input_ids_sha256=row['input_ids_sha256'],
                       sampling_seed=row['sampling_seed'], status='failed', error=repr(exc),
                       excluded_from_successful_results=True,
                       action='Restart in a fresh worker; retained as missing until explicitly retried'))
                raise
            atomic(folder / f"{row['index']:06d}.json", result)
            atomic(ROOT / 'checkpoint.json', dict(run_id=args.run_id, index=row['index'],
                   state='request_complete', run_fingerprint=fingerprint))
            status('formal_request_complete', run=args.run_id, index=row['index'],
                   generated_tokens=result['generated_tokens'])
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            lock.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
