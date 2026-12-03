"""Pinned official scoring and complete method identities for resume/reuse."""
import importlib.util
import importlib.metadata
import json
import sys
from common import ROOT, LEGACY, MODEL, MANIFEST, GENERATION, sha, digest, atomic


def load_scorers():
    sources = json.loads((LEGACY / 'vendor/official_sources.json').read_text())
    for relative, info in sources.items():
        if relative.startswith('vendor/'):
            if sha(LEGACY / relative) != info['sha256']:
                raise RuntimeError(f'Pinned scorer changed: {relative}')
    sys.path.insert(0, str(LEGACY / 'vendor'))
    spec = importlib.util.spec_from_file_location('frozen_factorial_scorers', LEGACY / 'src/score.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = LEGACY
    return module


def fingerprint_for_config(config, ready):
    return digest(dict(validation_fingerprint=ready['fingerprint'], model=str(MODEL),
                       generation=GENERATION, method=config,
                       scorer_sha256=ready['external_files'][str(LEGACY / 'src/score.py')],
                       official_sources_sha256=ready['external_files'][str(LEGACY / 'vendor/official_sources.json')]))


def run_identity(config, role='inference'):
    # Common sources and assets are frozen after runtime validation. Individual
    # request records also carry case/input/seed identity, independent of index.
    ready = json.loads((ROOT / 'readiness.json').read_text())
    if not ready['passed']:
        raise RuntimeError('Runtime verification has not passed')
    for relative, expected in ready['frozen_files'].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f'Validated source changed: {relative}')
    for absolute, expected in ready['external_files'].items():
        if sha(absolute) != expected:
            raise RuntimeError(f'Validated model/scorer/upstream file changed: {absolute}')
    for package, expected in ready['environments'][role].items():
        if importlib.metadata.version(package) != expected:
            raise RuntimeError(f'Validated {role} package changed: {package}')
    return fingerprint_for_config(config, ready)


def verify_result(record, row, fingerprint):
    if record['run_fingerprint'] != fingerprint:
        from result_imports import certified_record
        ready = json.loads((ROOT / 'readiness.json').read_text())
        if not certified_record(record, fingerprint, ready, fingerprint_for_config):
            raise RuntimeError('Method/source identity mismatch')
    if (record['case_id'], record['input_ids_sha256'], record['sampling_seed']) != (
            row['case_id'], row['input_ids_sha256'], row['sampling_seed']):
        raise RuntimeError('Input/seed identity mismatch')
    if record['artificial_output_limit'] is not None or record['input_truncated']:
        raise RuntimeError('Validation or truncated output cannot enter formal results')
    if record['finish_reason'] not in ('eos', 'native_context_limit'):
        raise RuntimeError('Incomplete request cannot enter formal results')


def score_folder(folder, fingerprint):
    scorers = load_scorers()
    assert sha(ROOT / 'inputs/cases.jsonl') == MANIFEST['cases_sha256']
    rows = {r['index']: r for r in map(json.loads, (ROOT / 'inputs/cases.jsonl').read_text().splitlines())}
    complete = 0
    for path in sorted(folder.glob('[0-9]*.json')):
        record = json.loads(path.read_text())
        row = rows[record['index']]
        verify_result(record, row, fingerprint)
        destination = folder / 'scores' / path.name
        if destination.exists():
            previous = json.loads(destination.read_text())
            assert previous['generation_sha256'] == sha(path)
        else:
            if row['dataset'] == 'humaneval':
                graded = scorers.human_score(record['text'], row['source_row'])
            elif row['dataset'] == 'math500':
                graded = scorers.math_score(record['text'], row['source_row'])
            else:
                graded = scorers.longbench_score(record['text'], row['source_row'], row['dataset'])
            atomic(destination, dict(case_id=row['case_id'], index=row['index'], dataset=row['dataset'],
                                     generation_sha256=sha(path), natural_completion=record['natural_completion'],
                                     thinking_complete=record['thinking_complete'], **graded))
        complete += 1
    atomic(folder / 'scoring_status.json', dict(scored=complete, expected=90, complete=complete == 90))
