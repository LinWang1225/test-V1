"""Shared operational screening policy for the primary queue, study and reports."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def policy(root=ROOT):
    value = json.loads((Path(root) / 'operations/context_limit_policy.json').read_text())
    expected = dict(authorized_by='user', screen_policy='all_quantized_configurations',
                    trigger='native_context_limit_or_timeout_with_paired_fp16_eos',
                    scope='full4_family_other_single_configuration',
                    screening_mode='fixed_abnormal_case_count')
    if any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise ValueError('Invalid authorized screening policy')
    count = value.get('prune_at_abnormal_cases')
    if type(count) is not int or count < 1:
        raise ValueError('Screening requires a positive integer case threshold')
    return value
