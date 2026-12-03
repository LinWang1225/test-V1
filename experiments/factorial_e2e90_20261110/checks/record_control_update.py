"""Record scheduling-only changes while preserving verified inference results."""
from pathlib import Path
import copy
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, digest, requests
from run_controls import exclusions


def main():
    certificate = json.loads((ROOT / 'result_reuse.json').read_text())
    original = certificate['source_readiness']
    assert original['passed']
    allowed = {'src/run_queue.py', 'src/phase_order.py', 'src/quality_io.py',
               'checks/phase_order.json', 'checks/quality_io.json'}
    changed = {name for name, value in original['frozen_files'].items() if sha(ROOT / name) != value}
    assert changed <= allowed, changed - allowed
    assert all(sha(ROOT / name) == value for name, value in certificate['unchanged_frozen_files'].items())
    evidence = json.loads((ROOT / 'checks/user_skip.json').read_text())
    assert evidence['passed']
    for name, expected in evidence['code_sha256'].items():
        assert sha(ROOT / 'src' / name) == expected
    for name, source in [('quality_io', 'quality_io.py'), ('phase_order', 'phase_order.py')]:
        report = json.loads((ROOT / 'checks' / f'{name}.json').read_text())
        assert report['passed']
        key = 'code_sha256' if name == 'quality_io' else 'phase_code_sha256'
        assert report[key] == sha(ROOT / 'src' / source)
    updated = copy.deepcopy(original)
    updated.pop('fingerprint')
    for name in changed:
        updated['frozen_files'][name] = sha(ROOT / name)
    additions = ['src/run_controls.py', 'src/result_imports.py', 'result_reuse.json',
                 'checks/validate_user_skip.py', 'checks/record_control_update.py', 'checks/user_skip.json']
    for name in additions:
        updated['frozen_files'][name] = sha(ROOT / name)
    excluded = exclusions(ROOT)
    updated.update(status='ready_with_user_authorized_scheduling_exclusions',
                   parent_validation_fingerprint=original['fingerprint'],
                   operational_revision='user_skip_20261111', formal_runs_started=True,
                   active_primary_including_controls=145 - len(excluded),
                   active_primary_required_generations=(145 - len(excluded)) * 90,
                   user_excluded_runs=list(excluded),
                   mutable_operational_controls=dict(path='run_controls.json',
                       scope='Explicit user exclusions affect scheduling and reporting coverage only; they never mark a skipped run completed or change inference parameters'),
                   immutable_result_imports=dict(path='result_reuse.json', certified_records=len(certificate['records']),
                       scope='Exact prior records; all inference code, fitted assets, inputs, generation, model and scorer identities unchanged'))
    updated['execution_order'] = ['primary_3bit_with_controls_excluding_user_skips', 'extension_2bit_after_all_required_primary_scored']
    updated['fingerprint'] = digest(updated)
    atomic(ROOT / 'readiness.json', updated)
    from generate import configuration
    from quality_io import verify_result, fingerprint_for_config
    fingerprint = fingerprint_for_config(configuration('fp16'), updated)
    rows = requests()
    for path in sorted((ROOT / 'results/fp16').glob('[0-9]*.json')):
        record = json.loads(path.read_text())
        verify_result(record, rows[record['index']], fingerprint)
    from phase_order import primary_completion
    completion = primary_completion()
    assert completion['expected_configs'] == 144 and completion['complete_configs'] == 1
    assert completion['user_excluded_runs'] == ['E0_B0_R0_full4']
    atomic(ROOT / 'checks/control_update.json', dict(passed=True, scientific_changes=False,
           control_changes=sorted(changed), FP16_complete_records_reused=90,
           skipped_run='E0_B0_R0_full4', partial_records_preserved=41,
           active_primary_configurations=144, extension_blocked=True,
           next_run='E0_B0_R0_uniform3', readiness_fingerprint=updated['fingerprint']))
    print(json.dumps(dict(passed=True, reused_FP16=90, skipped='E0_B0_R0_full4',
                         next='E0_B0_R0_uniform3', primary_required=144,
                         extension_started=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
