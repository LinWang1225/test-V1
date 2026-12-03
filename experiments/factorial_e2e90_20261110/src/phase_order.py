"""An enforced barrier: finish and score all primary runs before any extension."""
import csv
import json
from pathlib import Path
from common import ROOT, MANIFEST, MODEL, LEGACY, GENERATION, sha, digest, requests
from run_controls import exclusions


def matrix():
    with (ROOT / 'run_matrix.csv').open() as stream:
        return list(csv.DictReader(stream))


def phase(run_id):
    matches = [row for row in matrix() if row['run_id'] == run_id]
    if len(matches) != 1:
        raise ValueError('Unknown run identity')
    return 'extension' if matches[0]['phase'] == 'extension' else 'primary'


def primary_completion(base=None, verify_hashes=True):
    base = ROOT if base is None else Path(base)
    plans = matrix()
    excluded = exclusions(ROOT)
    if not set(excluded) <= {row['run_id'] for row in plans}:
        raise RuntimeError('Unknown run in user exclusion list')
    planned = [row['run_id'] for row in plans if row['phase'] != 'extension']
    expected = [identity for identity in planned if identity not in excluded]
    readiness = json.loads((ROOT / 'readiness.json').read_text())
    request_rows = requests()
    missing = []
    for identity in expected:
        folder = base / 'results' / identity
        marker = folder / 'scoring_status.json'
        if not marker.exists():
            missing.append(dict(run_id=identity, reason='not_scored'))
            continue
        marker_data = json.loads(marker.read_text())
        if not marker_data.get('complete') or marker_data.get('scored') != 90 or marker_data.get('expected') != 90:
            missing.append(dict(run_id=identity, reason='scoring_incomplete'))
            continue
        successful = 0
        if not readiness.get('passed'):
            missing.append(dict(run_id=identity, reason='current_runtime_not_validated'))
            continue
        from generate import configuration
        from quality_io import fingerprint_for_config, verify_result
        fingerprint = fingerprint_for_config(configuration(identity), readiness)
        for index, case_id in enumerate(MANIFEST['case_ids']):
            generation = folder / f'{index:06d}.json'
            score = folder / 'scores' / generation.name
            if not generation.exists() or not score.exists():
                break
            record, grade = json.loads(generation.read_text()), json.loads(score.read_text())
            if record.get('case_id') != case_id or grade.get('case_id') != case_id:
                break
            try:
                verify_result(record, request_rows[index], fingerprint)
            except RuntimeError:
                break
            if record.get('input_ids_sha256') != request_rows[index]['input_ids_sha256'] or record.get('sampling_seed') != request_rows[index]['sampling_seed']:
                break
            if record.get('artificial_output_limit') is not None or record.get('input_truncated', True):
                break
            if record.get('finish_reason') not in ('eos', 'native_context_limit'):
                break
            if verify_hashes and grade.get('generation_sha256') != sha(generation):
                break
            if grade.get('grading_status') != 'graded':
                break
            successful += 1
        if successful != 90:
            missing.append(dict(run_id=identity, reason='missing_or_invalid_cases', verified_cases=successful))
    return dict(complete=not missing, expected_configs=len(expected), complete_configs=len(expected) - len(missing),
                expected_generations=len(expected) * 90, missing=missing,
                planned_primary_configs=len(planned), user_excluded_runs=[identity for identity in planned if identity in excluded])


def require_allowed(run_id):
    if run_id in exclusions(ROOT):
        raise RuntimeError(f'Configuration explicitly skipped by user: {run_id}')
    if phase(run_id) == 'extension':
        result = primary_completion()
        if not result['complete']:
            raise RuntimeError(f"2-bit extension deferred: primary completion {result['complete_configs']}/{result['expected_configs']}; all 3-bit runs and controls must finish and be scored first")
