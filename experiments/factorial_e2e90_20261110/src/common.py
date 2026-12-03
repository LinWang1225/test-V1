"""Shared identities and durable outputs for the 90-case factorial experiment."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PARENT = REPO / 'experiments/staged_vllm_recovery_20261106'
LEGACY = REPO / 'experiments/full_quality_20261027'
CAL_SOURCE = REPO / 'experiments/encoding_ablation_20261024/inputs/manifest.json'
MODEL = Path(json.loads((PARENT / 'run_manifest.json').read_text())['model'])
MANIFEST = json.loads((ROOT / 'inputs/manifest.json').read_text())
GENERATION = MANIFEST['generation']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def status(stage, **values):
    record = dict(stage=stage, pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'), **values)
    atomic(ROOT / 'status.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def requests():
    assert sha(ROOT / 'inputs/inference.jsonl') == MANIFEST['inference_sha256']
    result = [json.loads(line) for line in (ROOT / 'inputs/inference.jsonl').read_text().splitlines()]
    assert len(result) == 90 and [r['index'] for r in result] == list(range(90))
    assert all(digest(r['input_ids']) == r['input_ids_sha256'] for r in result)
    return result


def verify_upstream():
    baseline = json.loads((PARENT / 'source_baseline/manifest.json').read_text())
    source = Path(baseline['original_vllm_source'])
    changed = [name for name, value in baseline['source_sha256'].items() if sha(source / name) != value]
    if changed:
        raise RuntimeError(f'Upstream vLLM source changed: {changed}')
    return dict(source=str(source), files_checked=len(baseline['source_sha256']), changed=[])


def gpu_lock():
    import fcntl
    handle = (REPO / 'locks/staged_algorithm_gpu.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import subprocess
    occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if occupied:
        handle.close()
        raise RuntimeError('GPU is occupied; preserve the other experiment')
    return handle
