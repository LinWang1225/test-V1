"""User skip is permanent; immutable baseline imports retain exact identity."""
from pathlib import Path
import copy
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha
from run_controls import exclusions
from phase_order import matrix, require_allowed
from quality_io import fingerprint_for_config
from result_imports import certified_record


def main():
    excluded = exclusions(ROOT)
    assert 'E0_B0_R0_full4' in excluded
    try:
        require_allowed('E0_B0_R0_full4')
    except RuntimeError as exc:
        assert 'skipped by user' in str(exc)
    else:
        raise AssertionError('Skipped run can resume')
    active = [row for row in matrix() if row['phase'] != 'extension' and row['run_id'] not in excluded]
    assert len(active) == 144 and active[0]['run_id'] == 'fp16' and active[1]['run_id'] == 'E0_B0_R0_uniform3'
    certificate = json.loads((ROOT / 'result_reuse.json').read_text())
    assert all(sha(ROOT / name) == expected for name, expected in certificate['unchanged_frozen_files'].items())
    fake_ready = dict(fingerprint='control-plane-unit-fixture', external_files=certificate['source_readiness']['external_files'],
                      frozen_files=dict(certificate['unchanged_frozen_files'], **{'result_reuse.json': sha(ROOT / 'result_reuse.json')}))
    record = json.loads((ROOT / 'results/fp16/000000.json').read_text())
    target = fingerprint_for_config(certificate['methods']['fp16']['configuration'], fake_ready)
    assert certified_record(record, target, fake_ready, fingerprint_for_config)
    changed = copy.deepcopy(record)
    changed['generated_ids'] = changed['generated_ids'] + [0]
    assert not certified_record(changed, target, fake_ready, fingerprint_for_config)
    assert not certified_record(record, 'wrong-method', fake_ready, fingerprint_for_config)
    changed_ready = copy.deepcopy(fake_ready)
    first = next(iter(certificate['unchanged_frozen_files']))
    changed_ready['frozen_files'][first] = 'changed'
    assert not certified_record(record, target, changed_ready, fingerprint_for_config)
    atomic(ROOT / 'checks/user_skip.json', dict(passed=True, excluded_run='E0_B0_R0_full4',
           effective_primary_configurations=144, next_after_fp16='E0_B0_R0_uniform3',
           scientific_sources_and_assets_unchanged=True, exact_old_record_import_accepted=True,
           changed_record_wrong_method_and_changed_algorithm_rejected=True,
           code_sha256={name: sha(ROOT / 'src' / name) for name in ['run_controls.py', 'result_imports.py', 'quality_io.py', 'phase_order.py', 'run_queue.py']}))
    print('User skip, queue order, and exact immutable-result reuse passed')


if __name__ == '__main__':
    main()
