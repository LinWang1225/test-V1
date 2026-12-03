"""CPU audit: Jacobian derivatives, stored C3 curves, and calibration support.

No model inference, GPU access, asset mutation, or queue changes.
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import collections
import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from allocation import allocate
from assets import load_assets


def quantiles(x):
    return dict(zip(('min', 'p10', 'median', 'p90', 'max'),
                    map(float, np.quantile(x, [0, .1, .5, .9, 1]))))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derivatives():
    torch.manual_seed(20261117)
    results = []
    for d in (16, 128):
        for rotated in (False, True):
            q = torch.randn(4, d, dtype=torch.float64)
            k = torch.randn(5, d, dtype=torch.float64)
            v = torch.randn(5, d, dtype=torch.float64)
            if rotated:
                u, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
                uv, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
                q, k, v = q @ u, k @ u, v @ uv
            def attention(kk, vv):
                return (q @ kk.T / d ** .5).softmax(-1) @ vv
            p = (q @ k.T / d ** .5).softmax(-1)
            o = p @ v
            jk = torch.autograd.functional.jacobian(lambda kk: attention(kk, v), k, vectorize=True)
            jv = torch.autograd.functional.jacobian(lambda vv: attention(k, vv), v, vectorize=True)
            exact_k = jk.square().sum((0, 1))
            exact_v = jv.square().sum((0, 1))
            distance = (v[None] - o[:, None]).square().sum(-1)
            formula_k = torch.einsum('gt,gc->tc', p.square() * distance, q.square()) / d
            formula_v = p.square().sum(0)[:, None].expand_as(v)
            ek = float((exact_k - formula_k).abs().max())
            ev = float((exact_v - formula_v).abs().max())
            assert torch.allclose(exact_k, formula_k, atol=1e-11, rtol=1e-10)
            assert torch.allclose(exact_v, formula_v, atol=1e-11, rtol=1e-10)
            # Whole-output first-order error also contains cross-token terms.
            # In V, equal-sign errors correlate and can invalidate diagonal sums.
            delta = torch.ones_like(v) * 1e-3
            actual = (attention(k, v + delta) - attention(k, v)).square().sum()
            diagonal = (formula_v * delta.square()).sum()
            results.append(dict(d=d, rotated=rotated, max_abs_K_error=ek, max_abs_V_error=ev,
                                correlated_V_actual_to_diagonal_squared_error=float(actual / diagonal)))
    return results


def reconstruct(x, asset, side):
    # Independent R3 deployed normalization, with rounded FP16 metadata.
    n, h, t, c = x.shape
    g = 128 if side == 0 else 32
    chunks = x.reshape(n, h, t // g, g, c)
    m = chunks.mean(3)
    variance = ((chunks - m[..., None, :]) ** 2).mean(3)
    mu = np.repeat(m.astype(np.float16).astype(np.float32), g, axis=2)
    sigma = np.repeat(np.maximum(np.sqrt(variance), 1e-4).astype(np.float16).astype(np.float32), g, axis=2)
    z = (x - mu) / sigma
    outputs = []
    for head in range(h):
        code = (z[:, head, :, :, None] > asset[f't2_{side}'][head]).sum(-1)
        for depth in (3, 4):
            code = code * 2 + (z[:, head] > asset[f't{depth}_{side}'][head][code])
        errors = []
        for depth in range(5):
            values = asset[f'lut_{side}'][head][(1 << depth) - 1 + (code >> (4 - depth))]
            errors.append((mu[:, head] + sigma[:, head] * values - x[:, head]) ** 2)
        outputs.append(np.stack(errors, -1))
    return np.stack(outputs, 1)


def layer_audit(layer):
    arrays = collections.defaultdict(list)
    paths = sorted((ROOT / 'calibration').glob('*.npz'))
    for path in paths:
        with np.load(path) as archive:
            for name in ('x', 'q', 'p', 'o'):
                arrays[name].append(archive[f'{name}{layer}'].astype(np.float32))
    arrays = {name: np.concatenate(parts) for name, parts in arrays.items()}
    x, q, p, o = (arrays[name] for name in ('x', 'q', 'p', 'o'))
    # This expression follows the autograd-verified derivative independently.
    distance = ((x[:, 1, :, None] - o[:, :, :, None]) ** 2).sum(-1)
    weights_k = np.einsum('nhgt,nhgc->nhtc', p ** 2 * distance, q ** 2, optimize=True) / 128
    weights_v = np.broadcast_to((p ** 2).sum(2)[..., None], weights_k.shape)
    weights = (weights_k, weights_v)
    with np.load(ROOT / 'assets' / f'E0_B0_R3_layer{layer:02}.npz') as archive:
        asset = {name: archive[name] for name in archive.files}
    side_reports = []
    for side in range(2):
        error = reconstruct(x[:, side], asset, side)
        w = weights[side]
        denominator = w.sum((0, 2))
        jac = (w[..., None] * error).sum((0, 2)) / denominator.clip(1e-30)[..., None]
        mse = error.mean((0, 2))
        delta_j = float(np.max(np.abs(jac - asset['jacobian'][side])))
        delta_m = float(np.max(np.abs(mse - asset['mse'][side])))
        assert np.allclose(jac, asset['jacobian'][side], atol=1e-5, rtol=3e-5)
        assert np.allclose(mse, asset['mse'][side], atol=1e-5, rtol=3e-5)
        # Quantify concentration across tokens, decode events, and requests.
        ess_token = denominator.astype(np.float64) ** 2 / np.sum(w.astype(np.float64) ** 2, axis=(0, 2)).clip(1e-100)
        event_mass = w.sum(2).astype(np.float64)
        ess_event = event_mass.sum(0) ** 2 / (event_mass ** 2).sum(0).clip(1e-100)
        request_mass = event_mass.reshape(60, 4, 8, 128).sum(1)
        ess_request = request_mass.sum(0) ** 2 / (request_mass ** 2).sum(0).clip(1e-100)
        largest_request = request_mass.max(0) / request_mass.sum(0).clip(1e-100)
        # A coherent leave-one-request-out perturbation (all four events removed).
        # It tests curve sensitivity; it is not a held-out quality evaluation.
        request_numerator = (w[..., None] * error).sum(2).astype(np.float64).reshape(60, 4, 8, 128, 5).sum(1)
        strongest = int(request_mass.sum((1, 2)).argmax())
        total_mass = request_mass.sum(0)
        total_numerator = request_numerator.sum(0)
        reference_j = total_numerator / total_mass[..., None].clip(1e-100)
        loo_j = ((total_numerator - request_numerator[strongest]) /
                 (total_mass - request_mass[strongest])[..., None].clip(1e-100))
        assert (loo_j >= 0).all() and np.isfinite(loo_j).all()
        changes = []
        for event in np.linspace(0, 239, 12, dtype=int):
            if side == 0:
                importance = torch.from_numpy((q[event] ** 2).sum(1) / 128)[:, None, :, None]
                risks = [importance * torch.from_numpy(cv.astype(np.float32))[:, None] * 128
                         for cv in (reference_j, loo_j)]
            else:
                importance = torch.from_numpy((p[event] ** 2).sum(1))[..., None]
                risks = [importance * torch.from_numpy(cv.astype(np.float32)).sum(1)[:, None]
                         for cv in (reference_j, loo_j)]
            depths = [allocate(risk, torch.tensor(128), 3 * 8 * 128 * 128) for risk in risks]
            changes.append(float((depths[0] != depths[1]).float().mean()))
        side_reports.append(dict(side='K' if side == 0 else 'V',
                                 max_abs_recomputed_J_error=delta_j, max_abs_recomputed_D_error=delta_m,
                                 ESS_tokens_out_of_30720=quantiles(ess_token),
                                 ESS_events_out_of_240=quantiles(ess_event),
                                 ESS_requests_out_of_60=quantiles(ess_request),
                                 largest_request_weight_fraction=quantiles(largest_request),
                                 calibration_mean_sensitivity=quantiles(denominator / (240 * 128)),
                                 J_over_D_at_depth3=quantiles(jac[..., 3] / mse[..., 3].clip(1e-30)),
                                 J_increasing_error_steps=int((np.diff(jac, axis=-1) > 0).sum()),
                                 leave_one_request_out=dict(
                                     removed_request=paths[strongest].stem,
                                     removed_fraction_of_total_weight=float(request_mass[strongest].sum() / total_mass.sum()),
                                     depth3_relative_curve_change=quantiles(np.abs(loo_j[..., 3] - reference_j[..., 3]) / reference_j[..., 3].clip(1e-30)),
                                     single_page_allocation_changed_fraction=quantiles(changes),
                                     scope='12 captured queries; 128-token page only; separate 3-bit side budget; not native full-context replay')))
    return dict(layer=layer, identity='E0_B0_R3', sides=side_reports)


def assets_and_allocation():
    reports = []
    for layer in range(36):
        path = ROOT / 'assets' / f'E0_B0_R3_layer{layer:02}.npz'
        marker = json.loads((ROOT / 'assets' / f'layer{layer:02}_ready.json').read_text())
        assert sha(path) == marker['files'][path.name]
        assert sha(ROOT / 'src/fit_assets.py') == marker['identity']['fit_code_sha256']
        c3 = load_assets('E0_B0_R3', layer, 'C3', device='cpu')
        c1 = load_assets('E0_B0_R3', layer, 'C1', device='cpu')
        with np.load(path) as a:
            for side in range(2):
                assert np.array_equal(c3[side]['curve'].numpy(), a['jacobian'][side])
                assert np.array_equal(c1[side]['curve'].numpy(), a['mse'][side])
                assert c3[side]['curve'].dtype == torch.float32
        # Test actual C3 curves, ragged pages, padding, and both payload caps.
        torch.manual_seed(layer)
        for n in (127, 128, 129, 257):
            pages = (n + 127) // 128 + 1
            counts = (n - torch.arange(pages) * 128).clamp(0, 128)[None, :, None]
            importance = torch.randn(8, 4, 128).square().sum(1) / 128
            risk = importance[:, None, :, None] * c3[0]['curve'][:, None] * counts[..., None]
            for budget in (2, 3):
                depth = allocate(risk, counts, budget * 8 * n * 128)
                used = int((depth.long() * counts).sum())
                assert used <= budget * 8 * n * 128
                assert (depth[:, -1] == 0).all()
                reports.append(dict(layer=layer, n=n, budget=budget, used_fraction=used / (budget * 8 * n * 128)))
    return dict(assets_checked=36, C3_loads_exact_FP32_J=True, C1_loads_exact_D=True,
                asset_hash_and_fitter_source_match=True, allocation_checks=len(reports),
                K_budget_usage_fraction=quantiles([r['used_fraction'] for r in reports]))


def main():
    torch.set_num_threads(2)
    result = dict(created_at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                  scope='CPU-only audit; no GPU, formal inference, asset updates or queue changes',
                  derivative_checks=derivatives(), assets_and_allocation=assets_and_allocation(), layers=[])
    for layer in (0, 13, 32):
        print('AUDITING_LAYER', layer, flush=True)
        report = layer_audit(layer)
        result['layers'].append(report)
        print(json.dumps(report), flush=True)
    output = ROOT / 'reports' / ('c3_audit_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')
    result['source_sha256'] = {name: sha(ROOT / name) for name in (
        'src/fit_assets.py', 'src/calibration_backend.py', 'src/assets.py',
        'src/graph_layer.py', 'src/runtime_layer.py', 'src/allocation.py', 'reports/audit_c3.py')}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print('OUTPUT', output, flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != 'layers'}), flush=True)


if __name__ == '__main__':
    main()
