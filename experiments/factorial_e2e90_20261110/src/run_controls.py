"""Explicit user scheduling exclusions; never represent them as completed runs."""
import json
from pathlib import Path
from common import ROOT


def exclusions(root=ROOT):
    path = Path(root) / 'run_controls.json'
    if not path.exists():
        return {}
    controls = json.loads(path.read_text())
    result = controls.get('excluded_runs', {})
    for identity, entry in result.items():
        if (entry.get('status') != 'user_skipped' or entry.get('authorized_by') != 'user'
                or not entry.get('exclude_from_main_comparison') or not entry.get('reason')):
            raise RuntimeError(f'Invalid scheduling exclusion: {identity}')
    return result
