"""Temporary stage restriction, independent of per-configuration elimination."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def policy(root=ROOT):
    value = json.loads((Path(root) / 'operations/queue_scope_policy.json').read_text())
    if value.get('authorized_by') != 'user' or type(value.get('defer_budget2')) is not bool:
        raise ValueError('Invalid authorized queue scope')
    return value


def effective_through(requested, root=ROOT):
    if requested not in ('primary', 'extension'):
        raise ValueError('Unknown queue stage')
    return 'primary' if policy(root)['defer_budget2'] else requested
