"""The extension barrier rejects missing primary runs and incomplete scores."""
from pathlib import Path
import json
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, requests, digest, MODEL, LEGACY, GENERATION
import phase_order as phases
from generate import configuration
from phase_order import matrix, phase, primary_completion, require_allowed


def main():
    rows = matrix()
    assert len(rows) == 265 and all(row['phase'] != 'extension' for row in rows[:145])
    assert all(row['phase'] == 'extension' for row in rows[145:])
    require_allowed('E0_B0_R0_C0_budget3_S0')
    rejected = False
    try:
        require_allowed('E0_B0_R0_C0_budget2_S0')
    except RuntimeError as exc:
        assert 'extension deferred' in str(exc)
        rejected = True
    assert rejected
    with tempfile.TemporaryDirectory(prefix='factorial-primary-barrier-') as directory:
        base = Path(directory)
        empty = primary_completion(base)
        assert not empty['complete'] and empty['complete_configs'] == 0
        atomic(base / 'results/fp16/scoring_status.json', dict(complete=True, scored=89, expected=90))
        incomplete = primary_completion(base)
        assert not incomplete['complete'] and incomplete['complete_configs'] == 0
        atomic(base / 'results/fp16/scoring_status.json', dict(complete=True, scored=90, expected=90))
        fabricated = primary_completion(base)
        assert not fabricated['complete'] and fabricated['complete_configs'] == 0
    # A tiny temporary queue retains all 90 actual case identities, but contains
    # only one primary method. These are synthetic guard fixtures, not answers
    # or experimental quality results. No production result file is touched.
    with tempfile.TemporaryDirectory(prefix='factorial-primary-success-') as directory:
        base = Path(directory)
        prior_root, prior_matrix = phases.ROOT, phases.matrix
        phases.ROOT = base
        phases.matrix = lambda: [dict(run_id='fp16', phase='shared'), dict(run_id='E0_B0_R0_C0_budget2_S0', phase='extension')]
        try:
            ready = dict(passed=True, fingerprint='guard-fixture', external_files={
                str(LEGACY / 'src/score.py'): 'scorer', str(LEGACY / 'vendor/official_sources.json'): 'official'})
            atomic(base / 'readiness.json', ready)
            fingerprint = digest(dict(validation_fingerprint=ready['fingerprint'], model=str(MODEL),
                                      generation=GENERATION, method=configuration('fp16'),
                                      scorer_sha256='scorer', official_sources_sha256='official'))
            for row in requests():
                path = base / 'results/fp16' / f"{row['index']:06d}.json"
                atomic(path, dict(case_id=row['case_id'], input_ids_sha256=row['input_ids_sha256'],
                                  sampling_seed=row['sampling_seed'], run_fingerprint=fingerprint,
                                  artificial_output_limit=None, input_truncated=False, finish_reason='eos'))
                atomic(path.parent / 'scores' / path.name, dict(case_id=row['case_id'], grading_status='graded', generation_sha256=sha(path)))
            atomic(base / 'results/fp16/scoring_status.json', dict(complete=True, scored=90, expected=90))
            assert phases.primary_completion()['complete']
            phases.require_allowed('E0_B0_R0_C0_budget2_S0')
            atomic(base / 'results/fp16/scoring_status.json', dict(complete=True, scored=89, expected=90))
            assert not phases.primary_completion()['complete']
            try:
                phases.require_allowed('E0_B0_R0_C0_budget2_S0')
            except RuntimeError:
                pass
            else:
                raise AssertionError('Extension accepted an incomplete primary score set')
        finally:
            phases.ROOT, phases.matrix = prior_root, prior_matrix
    atomic(ROOT / 'checks/phase_order.json', dict(passed=True, primary_configurations=145,
           required_primary_generations_and_scores=13050, extension_configurations=120,
           matrix_primary_first=True, direct_2bit_entry_blocked=True,
           empty_incomplete_and_fabricated_completion_blocked=True,
           complete_identity_matched_primary_opens_extension=True,
           phase_code_sha256=sha(ROOT / 'src/phase_order.py')))
    print('Primary-first queue and direct extension guard passed')


if __name__ == '__main__':
    main()
