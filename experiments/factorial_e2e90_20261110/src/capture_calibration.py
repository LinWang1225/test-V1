"""Capture the fixed 60 calibration requests with native vLLM, resumably."""
import os
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
from pathlib import Path
import json
import numpy as np
import torch
from common import ROOT, MODEL, CAL_SOURCE, sha, digest, atomic, status, gpu_lock, requests, verify_upstream


def main():
    lock = gpu_lock()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    audit = verify_upstream()
    cal = [r for r in json.loads(CAL_SOURCE.read_text()) if r['split'] == 'calibration']
    assert len(cal) == 60
    assert {r['case_id'] for r in cal}.isdisjoint(r['case_id'] for r in requests())
    identity = dict(source_sha256=sha(CAL_SOURCE), code_sha256=sha(__file__),
                    backend_sha256=sha(ROOT / 'src/calibration_backend.py'),
                    model=str(MODEL), positions=[1, 8, 32, 64], page_tokens=128,
                    sampling='greedy 64 decode queries, ignore EOS; original frozen non-thinking calibration token IDs',
                    change_from_historical_capture='One continuous 128-token page per event, replacing 32 random tokens per event; 4x KV sample mass is identical across all E/B/R fits',
                    calibration_scope='Calibration only; this 65-output-token budget is never used for evaluation')
    identity['fingerprint'] = digest(identity)
    folder = ROOT / 'calibration'
    folder.mkdir(exist_ok=True)
    if (folder / 'manifest.json').exists():
        assert json.loads((folder / 'manifest.json').read_text())['identity'] == identity
    pending = []
    for row in cal:
        path = folder / (row['case_id'].replace('/', '_') + '.npz')
        meta = path.with_suffix('.json')
        if path.exists() and meta.exists():
            previous = json.loads(meta.read_text())
            assert previous['fingerprint'] == identity['fingerprint'] and previous['sha256'] == sha(path)
        else:
            pending.append(row)
    if not pending:
        status('calibration_verified', complete=60)
        return
    from calibration_backend import install, STATE
    install()
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(MODEL), dtype='float16', max_model_len=40960,
              block_size=128, max_num_seqs=1, max_num_batched_tokens=512,
              kv_cache_memory_bytes=36 * 2 * 8 * 128 * 2 * (40960 + 128),
              gpu_memory_utilization=.8, enable_prefix_caching=False,
              enable_chunked_prefill=True, distributed_executor_backend='uni',
              async_scheduling=False, generation_config='vllm', seed=20261024,
              attention_config=dict(backend='FLASH_ATTN'), enforce_eager=True,
              disable_log_stats=True)
    engine = llm.llm_engine
    completed = 60 - len(pending)
    atomic(folder / 'manifest.json', dict(identity=identity, completed=completed, expected=60, upstream=audit))
    try:
        for row in pending:
            status('capturing_contiguous_calibration', case_id=row['case_id'], completed=completed, total=60)
            STATE.active = True
            STATE.phase = 'prefill'
            STATE.position = 0
            STATE.case_id = row['case_id']
            STATE.arrays = {}
            STATE.layers = set()
            engine.add_request('cal-' + str(completed), dict(prompt_token_ids=row['input_ids']),
                               SamplingParams(temperature=0, max_tokens=65, ignore_eos=True))
            remaining, decode = len(row['input_ids']), 0
            while engine.has_unfinished_requests():
                STATE.phase = 'prefill' if remaining else 'decode'
                STATE.position = 0 if remaining else decode + 1
                STATE.scheduled = 0
                engine.step()
                assert STATE.scheduled > 0
                if remaining:
                    remaining -= STATE.scheduled
                    assert remaining >= 0
                else:
                    assert STATE.scheduled == 1
                    decode += 1
            STATE.active = False
            assert decode == 64 and STATE.layers == set(range(36))
            arrays = {name: np.stack(parts) for name, parts in STATE.arrays.items()}
            for layer in range(36):
                assert arrays[f'x{layer}'].shape == (4, 2, 8, 128, 128)
                assert arrays[f'event{layer}'][:, 0].tolist() == [1, 8, 32, 64]
            path = folder / (row['case_id'].replace('/', '_') + '.npz')
            temp = path.with_suffix('.tmp.npz')
            np.savez_compressed(temp, **arrays)
            os.replace(temp, path)
            atomic(path.with_suffix('.json'), dict(case_id=row['case_id'], input_ids_sha256=digest(row['input_ids']),
                                                  fingerprint=identity['fingerprint'], sha256=sha(path), layers=36))
            completed += 1
            atomic(folder / 'manifest.json', dict(identity=identity, completed=completed, expected=60,
                                                  upstream=audit, complete=completed == 60))
    finally:
        engine.model_executor.shutdown()
        lock.close()
    status('calibration_complete', completed=60)


if __name__ == '__main__':
    main()
