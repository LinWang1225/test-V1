"""Accept exact historical records only after a verified control-plane change."""
import json
from common import ROOT, sha, digest


def certified_record(record, target_fingerprint, current_ready, fingerprint_for_config):
    relative = 'result_reuse.json'
    path = ROOT / relative
    expected = current_ready.get('frozen_files', {}).get(relative)
    if not expected or not path.exists() or sha(path) != expected:
        return False
    certificate = json.loads(path.read_text())
    method = certificate['methods'].get(record.get('run_id'))
    if not method or record.get('run_fingerprint') != method['source_fingerprint']:
        return False
    if record.get('method') != method['configuration']:
        return False
    if target_fingerprint != fingerprint_for_config(method['configuration'], current_ready):
        return False
    if certificate['source_readiness_fingerprint'] != certificate['source_readiness']['fingerprint']:
        return False
    for relative, value in certificate['unchanged_frozen_files'].items():
        if current_ready['frozen_files'].get(relative) != value:
            return False
    if current_ready['external_files'] != certificate['source_readiness']['external_files']:
        return False
    key = f"{record.get('run_id')}:{record.get('index')}"
    entry = certificate['records'].get(key)
    return bool(entry and entry['case_id'] == record.get('case_id') and
                entry['canonical_record_sha256'] == digest(record))
