"""Scorer smoke tests and rejection of invalid resume identities."""
from pathlib import Path
import copy
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, requests
from quality_io import load_scorers, verify_result


def main():
    scorers = load_scorers()
    rows = [json.loads(line) for line in (ROOT / 'inputs/cases.jsonl').read_text().splitlines()]
    human = next(r for r in rows if r['dataset'] == 'humaneval')
    math = next(r for r in rows if r['dataset'] == 'math500')
    lb = next(r for r in rows if r['dataset'] == 'qasper')
    result = {}
    # Reference answers are used only inside this isolated scorer test.
    # They are never inputs to the sampler, codec, fitting, or controller.
    raw = human['source_row']
    result['human_positive'] = scorers.human_score(raw['prompt'] + raw['canonical_solution'], raw)['score']
    result['human_empty'] = scorers.human_score('', raw)['score']
    result['math_positive'] = scorers.math_score('\\boxed{' + math['source_row']['answer'] + '}', math['source_row'])['score']
    result['math_empty'] = scorers.math_score('', math['source_row'])['score']
    result['longbench_positive'] = scorers.longbench_score(lb['source_row']['answers'][0], lb['source_row'], 'qasper')['score']
    result['longbench_empty'] = scorers.longbench_score('', lb['source_row'], 'qasper')['score']
    assert result == {'human_positive': 1., 'human_empty': 0., 'math_positive': 1., 'math_empty': 0., 'longbench_positive': 1., 'longbench_empty': 0.}, result
    row = requests()[0]
    record = dict(run_fingerprint='method-id', case_id=row['case_id'], input_ids_sha256=row['input_ids_sha256'],
                  sampling_seed=row['sampling_seed'], artificial_output_limit=None, input_truncated=False,
                  finish_reason='eos')
    verify_result(record, row, 'method-id')
    rejected = []
    for key, value in [('run_fingerprint', 'stale-method'), ('input_ids_sha256', 'changed-input'),
                       ('sampling_seed', 1), ('case_id', 'another-case'),
                       ('artificial_output_limit', 4), ('input_truncated', True), ('finish_reason', 'failed')]:
        changed = dict(record, **{key: value})
        try:
            verify_result(changed, row, 'method-id')
        except RuntimeError:
            rejected.append(key)
        else:
            raise AssertionError(f'Accepted invalid reuse: {key}')
    atomic(ROOT / 'checks/quality_io.json', dict(passed=True, scorer_tests=result, rejected_reuse_fields=rejected,
           expected_cases=90, scope='Pinned official positive/empty scoring and formal-record resume identity guards',
           code_sha256=sha(ROOT / 'src/quality_io.py')))
    print(json.dumps(dict(passed=True, scorer_tests=result, rejected=rejected)))


if __name__ == '__main__':
    main()
