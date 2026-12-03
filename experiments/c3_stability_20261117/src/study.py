"""Isolated, resumable C3 reliability intervention; primary sources stay frozen."""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PRIMARY = REPO / 'experiments/factorial_e2e90_20261110'
sys.path.insert(0, str(PRIMARY / 'src'))
from common import atomic, digest, requests, sha

IDENTITY = 'E0_B0_R3'
ARMS = ('raw', 'ess_k', 'ess_kv', 'constant_kv')
BASE_CONFIG = dict(identity=IDENTITY, controller='C3', budget=3, uniform=None, representation='S0')


def read(path):
    return json.loads(Path(path).read_text())


def live(stage, **values):
    atomic(ROOT / 'status.json', dict(stage=stage, updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                    pid=os.getpid(), **values))


def blend(j, d, alpha, arm):
    import numpy as np
    if arm == 'raw':
        return j.copy()
    coefficient = np.array(alpha, dtype=np.float32, copy=True)
    if arm == 'ess_k':
        coefficient[1] = 1
    elif arm == 'constant_kv':
        coefficient[:] = coefficient.mean((1, 2), keepdims=True)
    elif arm != 'ess_kv':
        raise ValueError(arm)
    return (coefficient[..., None] * j + (1 - coefficient[..., None]) * d).astype(np.float32)


def support(weights):
    import numpy as np
    mass = weights.sum(2, dtype=np.float64).reshape(60, 4, 8, 128).sum(1)
    ess = mass.sum(0) ** 2 / (mass ** 2).sum(0).clip(1e-100)
    return mass, ess.clip(0, 60)


def offline_drift(arrays, weights, masses, ess, asset, tau):
    """Coherent request deletion, fixed codebooks, 12 single-page query probes."""
    import numpy as np
    import torch
    spec = importlib.util.spec_from_file_location('c3_audit_reference', PRIMARY / 'reports/audit_c3.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from allocation import allocate
    x, q, p = (arrays[k] for k in ('x', 'q', 'p'))
    j = asset['jacobian'].copy()
    j_loo = j.copy()
    ess_loo = ess.copy()
    deletion = []
    for side in range(2):
        error = module.reconstruct(x[:, side], asset, side)
        numerator = (weights[side][..., None] * error).sum(2, dtype=np.float64).reshape(60, 4, 8, 128, 5).sum(1)
        rm = masses[side]
        strongest = int(rm.sum((1, 2)).argmax())
        remaining = np.delete(rm, strongest, axis=0)
        j_loo[side] = (numerator.sum(0) - numerator[strongest]) / remaining.sum(0)[..., None].clip(1e-100)
        ess_loo[side] = remaining.sum(0) ** 2 / (remaining ** 2).sum(0).clip(1e-100)
        deletion.append(dict(side=side, request_index=strongest,
                             weight_fraction=float(rm[strongest].sum() / rm.sum())))
    alpha, alpha_loo = ess / (ess + tau), ess_loo / (ess_loo + tau)
    reports = []
    for arm in ARMS:
        full = blend(j, asset['mse'], alpha, arm)
        removed = blend(j_loo, asset['mse'], alpha_loo, arm)
        # Keep the MSE anchor fixed to isolate sensitivity to J estimation.
        for side in range(2):
            fractions = []
            for event in np.linspace(0, 239, 12, dtype=int):
                if side == 0:
                    importance = torch.from_numpy((q[event] ** 2).sum(1) / 128)[:, None, :, None]
                    risk = [importance * torch.from_numpy(cv[side])[:, None] * 128 for cv in (full, removed)]
                else:
                    importance = torch.from_numpy((p[event] ** 2).sum(1))[..., None]
                    risk = [importance * torch.from_numpy(cv[side]).sum(1)[:, None] for cv in (full, removed)]
                depths = [allocate(r, torch.tensor(128), 3 * 8 * 128 * 128) for r in risk]
                fractions.append(float((depths[0] != depths[1]).float().mean()))
            reports.append(dict(arm=arm, side=side, median_changed_fraction=float(np.median(fractions)),
                                max_changed_fraction=max(fractions)))
    return dict(deletions=deletion, comparisons=reports,
                scope='Calibration-only, fixed codebooks and MSE anchor; 12 single-page queries; no task-quality conclusion')


def prepare():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from quality_io import run_identity
    original_fp = run_identity(BASE_CONFIG)
    config = read(ROOT / 'protocol.json')
    assert config['tau_requests'] == 10 and config['identity'] == IDENTITY
    panel = [r for r in requests() if r['dataset'] == 'humaneval']
    assert len(panel) == 30 and [r['index'] for r in panel] == list(range(30))
    (ROOT / 'assets').mkdir(exist_ok=True)
    paths = sorted((PRIMARY / 'calibration').glob('*.npz'))
    files, summaries, drift = {}, [], []
    for layer in range(36):
        live('preparing_calibration_support', layer=layer, total_layers=36)
        parts = collections.defaultdict(list)
        for path in paths:
            with np.load(path) as a:
                for key in ('x', 'q', 'p', 'o'):
                    parts[key].append(a[f'{key}{layer}'].astype(np.float32))
        arrays = {key: np.concatenate(values) for key, values in parts.items()}
        x, q, p, o = (arrays[k] for k in ('x', 'q', 'p', 'o'))
        distance = ((x[:, 1, :, None] - o[:, :, :, None]) ** 2).sum(-1)
        wk = np.einsum('nhgt,nhgc->nhtc', p ** 2 * distance, q ** 2, optimize=True) / 128
        wv = np.broadcast_to((p ** 2).sum(2)[..., None], wk.shape)
        mk, ek = support(wk)
        mv, ev = support(wv)
        ess = np.stack((ek, ev))
        alpha = ess / (ess + config['tau_requests'])
        with np.load(PRIMARY / 'assets' / f'{IDENTITY}_layer{layer:02}.npz') as a:
            asset = {key: a[key] for key in a.files}
        values = dict(mse=asset['mse'], ess_requests=ess.astype(np.float32), alpha=alpha.astype(np.float32))
        values.update({arm: blend(asset['jacobian'], asset['mse'], alpha, arm) for arm in ARMS})
        destination = ROOT / 'assets' / f'layer{layer:02}.npz'
        np.savez_compressed(destination, **values)
        files[str(destination.relative_to(ROOT))] = sha(destination)
        summaries.append(dict(layer=layer, median_K_ess=float(np.median(ek)), median_V_ess=float(np.median(ev)),
                              mean_K_alpha=float(alpha[0].mean()), mean_V_alpha=float(alpha[1].mean())))
        if layer in (0, 13, 32):
            drift.append(dict(layer=layer, **offline_drift(arrays, (wk, wv), (mk, mv), ess, asset, config['tau_requests'])))
        print('prepared_layer', layer, flush=True)
    reuse = {}
    for row in panel:
        source = PRIMARY / 'results/E0_B0_R3_C3_budget3_S0' / f"{row['index']:06d}.json"
        if source.exists():
            from quality_io import verify_result
            record = read(source)
            verify_result(record, row, original_fp)
            assert record['method'] == BASE_CONFIG
            reuse[str(row['index'])] = dict(path=str(source), sha256=sha(source),
                                           run_fingerprint=record['run_fingerprint'])
    assert len(reuse) == 9
    sources = {'src/study.py': sha(Path(__file__)), 'protocol.json': sha(ROOT / 'protocol.json')}
    manifest = dict(schema_version=1, original_readiness_fingerprint=read(PRIMARY / 'readiness.json')['fingerprint'],
                    original_method_fingerprint=original_fp, protocol=config, files=files, sources=sources,
                    external_audit_source_sha256=sha(PRIMARY / 'reports/audit_c3.py'),
                    calibration_manifest_sha256=sha(PRIMARY / 'calibration/manifest.json'),
                    calibration_files={str(p): sha(p) for p in paths},
                    panel=[dict(index=r['index'], case_id=r['case_id'], input_ids_sha256=r['input_ids_sha256'],
                                sampling_seed=r['sampling_seed']) for r in panel],
                    reuse_raw=reuse, support_summary=summaries)
    manifest['fingerprint'] = digest(manifest)
    if (ROOT / 'manifest.json').exists() and any((ROOT / 'results').glob('*/*.json')):
        assert read(ROOT / 'manifest.json')['fingerprint'] == manifest['fingerprint'], 'Existing study results are immutable'
    atomic(ROOT / 'manifest.json', manifest)
    atomic(ROOT / 'offline_stability.json', dict(layers=drift, status='measured_before_task_generation'))
    check_cpu()
    live('prepared', manifest_fingerprint=manifest['fingerprint'])


def check_manifest(role='inference'):
    from quality_io import run_identity
    manifest = read(ROOT / 'manifest.json')
    assert digest({k: v for k, v in manifest.items() if k != 'fingerprint'}) == manifest['fingerprint']
    assert run_identity(BASE_CONFIG, role=role) == manifest['original_method_fingerprint']
    assert read(PRIMARY / 'readiness.json')['fingerprint'] == manifest['original_readiness_fingerprint']
    for name, expected in {**manifest['files'], **manifest['sources']}.items():
        assert sha(ROOT / name) == expected, name
    return manifest


def check_cpu():
    import numpy as np
    import torch
    from allocation import allocate
    torch.set_num_threads(2)
    m = check_manifest()
    checks = 0
    for layer in range(36):
        with np.load(ROOT / 'assets' / f'layer{layer:02}.npz') as a, np.load(PRIMARY / 'assets' / f'{IDENTITY}_layer{layer:02}.npz') as old:
            assert np.array_equal(a['raw'], old['jacobian'])
            assert np.array_equal(a['mse'], old['mse'])
            assert np.array_equal(blend(a['raw'], a['mse'], np.zeros_like(a['alpha']), 'ess_kv'), a['mse'])
            assert np.array_equal(blend(a['raw'], a['mse'], np.ones_like(a['alpha']), 'ess_kv'), a['raw'])
            assert np.array_equal(a['ess_k'][1], a['raw'][1])
            for arm in ARMS:
                cv = a[arm]
                assert cv.dtype == np.float32 and np.isfinite(cv).all() and (cv >= 0).all()
                assert np.allclose(cv, blend(a['raw'], a['mse'], a['alpha'], arm), rtol=2e-6, atol=1e-7)
                for side in range(2):
                    if side == 0:
                        count = torch.tensor([128, 1, 0])[None, :, None]
                        risk = torch.from_numpy(cv[side])[:, None] * count[..., None]
                    else:
                        count = torch.tensor(128)
                        risk = torch.from_numpy(cv[side]).sum(1)[:, None].expand(8, 129, 5)
                    depth = allocate(risk, count, 3 * 8 * 129 * 128)
                    assert int((depth.long() * count).sum()) <= 3 * 8 * 129 * 128
                    if side == 0:
                        assert not depth[:, -1].any()
                    checks += 1
    atomic(ROOT / 'cpu_validation.json', dict(passed=True, checks=checks,
           manifest_fingerprint=m['fingerprint'], endpoints_match_C1_C3=True, frozen_primary_unchanged=True))
    print('CPU_CHECKS_PASSED', checks, flush=True)


def paired(record, row):
    b = read(PRIMARY / 'results/fp16' / f"{row['index']:06d}.json")
    for key in ('index', 'case_id', 'input_ids_sha256', 'input_tokens', 'sampling_seed', 'generation_config'):
        assert record[key] == b[key]
    assert record['input_truncated'] is False and record['artificial_output_limit'] is None
    assert record['generated_tokens'] == len(record['generated_ids'])
    assert record['native_context_length'] == 40960
    assert record['finish_reason'] in ('eos', 'native_context_limit')
    if record['finish_reason'] == 'native_context_limit':
        assert record['input_tokens'] + record['generated_tokens'] == 40960
    return b['finish_reason'] == 'eos'


def study_fp(manifest, arm):
    return digest(dict(study=manifest['fingerprint'], arm=arm))


def verify(record, row, arm, manifest, path):
    paired(record, row)
    reuse = manifest['reuse_raw'].get(str(row['index'])) if arm == 'raw' else None
    if reuse:
        assert sha(path) == reuse['sha256']
        assert record['run_fingerprint'] == reuse['run_fingerprint'] and record['method'] == BASE_CONFIG
    else:
        assert record['run_fingerprint'] == study_fp(manifest, arm)
        assert record['run_id'] == 'c3_stability/' + arm
        assert record['method'] == dict(BASE_CONFIG, representation='study_' + arm)


def arm_state(arm, rows, manifest):
    records = []
    for row in rows:
        path = ROOT / 'results' / arm / f"{row['index']:06d}.json"
        if path.exists():
            record = read(path)
            verify(record, row, arm, manifest, path)
            records.append(record)
    eligible = [r for r in records if paired(r, r)]
    caps = sum(r['finish_reason'] == 'native_context_limit' for r in eligible)
    # The existing user-authorized screening rule also applies to this study.
    screened = len(eligible) >= 10 and caps / len(eligible) >= .1
    return dict(arm=arm, generated=len(records), expected=len(rows), paired_cases=len(eligible), paired_caps=caps,
                paired_cap_rate=caps / len(eligible) if eligible else None,
                status='screened_out' if screened else 'complete' if len(records) == len(rows) else 'pending',
                complete=not screened and len(records) == len(rows))


def run():
    import numpy as np
    manifest = check_manifest()
    assert read(ROOT / 'cpu_validation.json')['manifest_fingerprint'] == manifest['fingerprint']
    rows = requests()[:30]
    for index, entry in manifest['reuse_raw'].items():
        destination = ROOT / 'results/raw' / f'{int(index):06d}.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            assert sha(Path(entry['path'])) == entry['sha256']
            temporary = destination.with_suffix('.tmp')
            shutil.copyfile(entry['path'], temporary)
            os.replace(temporary, destination)
    states = [arm_state(a, rows, manifest) for a in ARMS]
    if all(s['status'] != 'pending' for s in states):
        atomic(ROOT / 'generation_status.json', dict(stage='finished', arms=states))
        return
    from common import gpu_lock
    lock = gpu_lock()
    import assets
    original_loader = assets.load_assets
    def loader(identity, layer, controller, representation='S0', device='cuda'):
        loaded = original_loader(identity, layer, controller, 'S0', device)
        if representation.startswith('study_'):
            assert identity == IDENTITY and controller == 'C3'
            arm = representation[len('study_'):]
            import torch
            with np.load(ROOT / 'assets' / f'layer{layer:02}.npz') as archive:
                cv = archive['mse' if arm == 'endpoint_mse' else arm]
                for side in range(2):
                    loaded[side]['curve'] = torch.tensor(cv[side], device=device, dtype=torch.float32)
        return loaded
    assets.load_assets = loader
    import graph_runner
    graph_runner.status = live
    runner = graph_runner.Runner()
    def configure(arm):
        runner.configure(**dict(BASE_CONFIG, representation='study_' + arm), diagnostics=True)
    try:
        # Each fresh process validates the new loader and every intervention on GPU.
        gate = []
        for arm in ('raw', 'endpoint_mse', 'ess_k', 'ess_kv', 'constant_kv'):
            configure(arm)
            result = runner.generate(rows[0], validation_max_tokens=4, probe_positions=(1,))
            assert len(result['diagnostics']) == 36 and set(result['decode_graph_modes']) == {'FULL'}
            if arm in ('raw', 'endpoint_mse'):
                baseline_arm = 'E0_B0_R3_C3_budget3_S0' if arm == 'raw' else 'E0_B0_R3_C1_budget3_S0'
                reference = read(PRIMARY / 'results' / baseline_arm / '000000.json')
                assert result['generated_ids'] == reference['generated_ids'][:4]
            else:
                again = runner.generate(rows[0], validation_max_tokens=4, probe_positions=(1,))
                assert again['generated_ids'] == result['generated_ids']
                assert [v['hist'] for v in result['layer_dispatch'].values()] == [v['hist'] for v in again['layer_dispatch'].values()]
            gate.append(dict(arm=arm, layers=36, full_graph=True, deterministic=True))
        atomic(ROOT / 'gpu_validation.json', dict(passed=True, manifest_fingerprint=manifest['fingerprint'], checks=gate))
        for arm in ARMS:
            state = arm_state(arm, rows, manifest)
            if state['status'] != 'pending':
                continue
            configure(arm)
            for row in rows:
                path = ROOT / 'results' / arm / f"{row['index']:06d}.json"
                if path.exists():
                    continue
                live('request_active', arm=arm, case_id=row['case_id'], index=row['index'])
                atomic(ROOT / 'checkpoint.json', dict(arm=arm, index=row['index'], state='request_active'))
                result = runner.generate(row)
                result.update(run_id='c3_stability/' + arm, run_fingerprint=study_fp(manifest, arm),
                              study_manifest_fingerprint=manifest['fingerprint'])
                atomic(path, result)
                verify(result, row, arm, manifest, path)
                atomic(ROOT / 'checkpoint.json', dict(arm=arm, index=row['index'], state='request_complete'))
                state = arm_state(arm, rows, manifest)
                atomic(ROOT / 'generation_status.json', dict(stage='running', active_arm=arm,
                       arms=[arm_state(a, rows, manifest) for a in ARMS]))
                if state['status'] != 'pending':
                    break
        atomic(ROOT / 'generation_status.json', dict(stage='finished', arms=[arm_state(a, rows, manifest) for a in ARMS]))
    finally:
        runner.close()
        lock.close()


def score():
    manifest = check_manifest(role='score')
    from quality_io import load_scorers
    scorers = load_scorers()
    gold = {r['index']: r for r in map(json.loads, (PRIMARY / 'inputs/cases.jsonl').read_text().splitlines())}
    for arm in ARMS:
        for path in sorted((ROOT / 'results' / arm).glob('[0-9]*.json')):
            record = read(path)
            verify(record, record, arm, manifest, path)
            destination = path.parent / 'scores' / path.name
            if destination.exists():
                assert read(destination)['generation_sha256'] == sha(path)
                continue
            graded = scorers.human_score(record['text'], gold[record['index']]['source_row'])
            atomic(destination, dict(case_id=record['case_id'], index=record['index'], dataset='humaneval',
                                     generation_sha256=sha(path), **graded))
    report()


def report():
    manifest = read(ROOT / 'manifest.json')
    rows = requests()[:30]
    groups = {}
    for arm in ARMS + ('C1_reference',):
        folder = PRIMARY / 'results/E0_B0_R3_C1_budget3_S0' if arm == 'C1_reference' else ROOT / 'results' / arm
        result = {}
        for row in rows:
            path = folder / f"{row['index']:06d}.json"
            if not path.exists():
                continue
            r = read(path)
            grade_path = folder / 'scores' / path.name
            grade = read(grade_path) if grade_path.exists() else None
            if grade:
                assert grade['generation_sha256'] == sha(path)
            ids = r['generated_ids'][-2048:]
            windows = [tuple(ids[i:i + 16]) for i in range(len(ids) - 15)]
            result[row['index']] = dict(case_id=r['case_id'], capped=r['finish_reason'] == 'native_context_limit',
                thinking_complete=r['thinking_complete'], generated_tokens=r['generated_tokens'],
                score=grade['score'] if grade else None,
                tail_duplicate_16gram_fraction=1 - len(set(windows)) / len(windows) if windows else 0,
                retrospectively_observed=row['index'] < 9)
        groups[arm] = result
    def summary(records):
        values = list(records)
        scores = [r['score'] for r in values if r['score'] is not None]
        return dict(n=len(values), caps=sum(r['capped'] for r in values), scored=len(scores),
                    correct=sum(scores), mean_output_tokens=sum(r['generated_tokens'] for r in values) / len(values) if values else None)
    matched = {}
    raw = groups['raw']
    for arm, data in groups.items():
        indices = sorted(set(raw) & set(data))
        matched[arm] = dict(n=len(indices), raw=summary(raw[i] for i in indices),
                           arm=summary(data[i] for i in indices),
                           rescued_caps=[raw[i]['case_id'] for i in indices if raw[i]['capped'] and not data[i]['capped']],
                           introduced_caps=[raw[i]['case_id'] for i in indices if not raw[i]['capped'] and data[i]['capped']])
    atomic(ROOT / 'report.json', dict(manifest_fingerprint=manifest['fingerprint'],
           states=read(ROOT / 'generation_status.json')['arms'], paired_with_raw=matched,
           per_case=groups, offline_stability=read(ROOT / 'offline_stability.json'),
           interpretation='Exploratory mechanistic intervention. Known first nine cases are retrospective; remaining cases are prospective. Early screening creates unequal panels: causal comparisons use only common case IDs. ESS-specific benefit requires comparison with matched constant mixing; quality improvement alone does not prove the noise hypothesis.'))
    live('finished', report=str(ROOT / 'report.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'check_cpu', 'run', 'score', 'report'))
    globals()[parser.parse_args().command]()
