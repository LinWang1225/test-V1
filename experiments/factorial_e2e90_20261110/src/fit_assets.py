"""Refit every E/B/R/layer asset on the same contiguous calibration blocks."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from common import ROOT, REPO, sha, digest, atomic, status

CODEC = REPO / 'experiments/encoding_ablation_20261024/src/codec.py'
spec = importlib.util.spec_from_file_location('frozen_histogram_codec', CODEC)
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)


def words(z, book):
    code = (z[..., None] > book['t2']).sum(-1)
    for depth in (3, 4):
        code = code * 2 + (z > book[f't{depth}'][code])
    return code.astype(np.uint8)


def tree(z, weights):
    flat = z.reshape(-1).astype(np.float64)
    weight = np.broadcast_to(weights, z.shape).reshape(-1).astype(np.float64)
    weight /= max(weight.mean(), 1e-30)
    limits = (float(flat.min()), float(flat.max()) + 1e-12)
    # Passing an explicit edge array makes NumPy sort each large input chunk.
    # Integer bins with the identical range use its linear-time uniform path.
    mass = np.histogram(flat, bins=8192, range=limits, weights=weight)[0]
    sums = np.histogram(flat, bins=8192, range=limits, weights=weight * flat)[0]
    valid = mass > 0
    if valid.sum() < 4:
        raise ValueError('Degenerate calibration histogram')
    book = codec.fit_tree(sums[valid] / mass[valid], mass[valid])
    code = words(z, book)
    # 0 bit must be exactly the reconstruction mean, even for weighted trees.
    lut = np.zeros(31, dtype=np.float16)
    for branch in range(2):
        mask = (code >> 3) == branch
        total = weight[mask.reshape(-1)].sum()
        lut[1 + branch] = np.sum(weight[mask.reshape(-1)] * flat[mask.reshape(-1)]) / max(total, 1e-30)
    for depth in (2, 3, 4):
        lut[(1 << depth) - 1:(1 << (depth + 1)) - 1] = book[f'c{depth}']
    return book, code, lut


def normalize(x, global_mean, global_scale, r, side):
    # x: sample, head, 128 arrived contiguous tokens, channel.
    n, h, t, c = x.shape
    group = 32 if r == 3 and side == 1 else 128
    chunks = x.reshape(n, h, t // group, group, c)
    mean = chunks.mean(3)
    variance = np.maximum(0, ((chunks - mean[..., None, :]) ** 2).mean(3))
    gm, gs = global_mean[None, :, None], global_scale[None, :, None]
    if r == 0:
        mu, sigma = np.broadcast_to(gm, mean.shape), np.broadcast_to(gs, mean.shape)
    elif r == 1:
        rms = np.sqrt(variance + (mean - gm) ** 2)
        alpha = np.maximum(rms / gs, 1e-4).astype(np.float16).astype(np.float32)
        mu, sigma = np.broadcast_to(gm, mean.shape), gs * alpha
    else:
        mu = mean.astype(np.float16).astype(np.float32)
        sigma = np.maximum(np.sqrt(variance), 1e-4).astype(np.float16).astype(np.float32)
    mu = np.repeat(mu, group, axis=2)
    sigma = np.repeat(sigma, group, axis=2)
    if not np.isfinite(sigma).all() or not (sigma > 0).all():
        raise ValueError('Invalid deployed FP16 scale')
    return (x - mu) / sigma, mu, sigma


def basis_for(x, b):
    if b == 0:
        return None
    if b == 1:
        return codec.hadamard().astype(np.float32)
    matrices = np.empty((2, 8, 128, 128), np.float32)
    for side in range(2):
        for h in range(8):
            values = x[:, side, h].reshape(-1, 128).astype(np.float64)
            values -= values.mean(0)
            covariance = values.T @ values / len(values)
            _, vectors = np.linalg.eigh(covariance)
            vectors = vectors[:, ::-1].copy()
            signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(128)])
            matrices[side, h] = vectors * signs[None]
    return matrices


def rotate(x, basis, side=None):
    if basis is None:
        return x.copy()
    if basis.ndim == 2:
        return x @ basis
    if side is None:
        return np.stack([rotate(x[:, s], basis, s) for s in range(2)], axis=1)
    return np.stack([x[:, h] @ basis[side, h] for h in range(8)], axis=1)


def fit_layer(layer):
    # Separate processes keep BLAS work bounded and fitting independent.
    cal_manifest = json.loads((ROOT / 'calibration/manifest.json').read_text())
    assert cal_manifest['complete'] and cal_manifest['completed'] == 60
    paths = sorted((ROOT / 'calibration').glob('*.npz'))
    assert len(paths) == 60
    # Verified once before workers start and audited again after fitting.
    # Rehashing several GiB for every layer would only repeat disk reads.
    origin = {p.name: json.loads(p.with_suffix('.json').read_text())['sha256'] for p in paths}
    identity = dict(calibration_fingerprint=cal_manifest['identity']['fingerprint'], calibration_files=origin,
                    fit_code_sha256=sha(__file__), tree_code_sha256=sha(CODEC), layer=layer,
                    histogram_bins=8192, lloyd_iterations=100, seed=20261024,
                    codebook='Per-side/per-head shared 4-bit nested tree; fit 1-bit conditional centroids; 0-bit standardized centroid zero',
                    objectives='K full diagonal attention-output Jacobian in selected basis; V attention squared; E1 V 0.5 ordinary MSE + 0.5 mean-normalized attention-weighted MSE, all in physical reconstruction units',
                    curves='MSE and normalized Jacobian-conditioned reconstruction MSE per transformed channel, all depths; live q^2 or p^2 is applied once at allocation time')
    fingerprint = digest(identity)
    marker = ROOT / 'assets' / f'layer{layer:02}_ready.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['fingerprint'] != fingerprint:
            raise RuntimeError('Refuse stale fitted assets')
        if all(sha(ROOT / 'assets' / name) == value for name, value in previous['files'].items()):
            return dict(layer=layer, verified=True, assets=24)
    values = defaultdict_arrays(paths, layer)
    original = values['x']
    q, p, o = values['q'], values['p'], values['o']
    # Output-Jacobian norm is invariant to the orthogonal V basis. Query
    # coordinates are recomputed for each K basis rather than rotating a diagonal.
    distance = ((original[:, 1, :, None] - o[:, :, :, None]) ** 2).sum(-1)
    outputs = {}
    training = []
    for b in range(3):
        basis = basis_for(original, b)
        x = rotate(original, basis)
        qr = rotate(q, basis, 0)
        wk = np.einsum('nhgt,nhgc->nhtc', p ** 2 * distance, qr ** 2, optimize=True) / 128
        wv = (p ** 2).sum(2)[..., None]
        weights = [wk, np.broadcast_to(wv, wk.shape)]
        mu = x.mean((0, 3)).astype(np.float16).astype(np.float32)
        sigma = np.maximum(x.std((0, 3)), 1e-4).astype(np.float16).astype(np.float32)
        for r in range(4):
            normalized = [normalize(x[:, s], mu[s], sigma[s], r, s) for s in range(2)]
            energy = np.stack([((x[:, s] - normalized[s][1]) ** 2).mean((0, 2)) for s in range(2)])
            fitted = {}
            for e in range(2):
                data = dict(mu=mu.astype(np.float16), sigma=sigma.astype(np.float16),
                            energy=energy.astype(np.float32), basis=np.empty(0, np.float32) if basis is None else basis)
                mse = np.empty((2, 8, 128, 5), np.float32)
                jac = np.empty_like(mse)
                for s in range(2):
                    z, local_mu, local_sigma = normalized[s]
                    side_weights = weights[s]
                    if e == 1 and s == 1:
                        mean_attention = side_weights.mean((0, 2, 3), keepdims=True).clip(1e-30)
                        side_weights = .5 + .5 * side_weights / mean_attention
                    # K is deliberately identical between E0 and E1.
                    if e == 1 and s == 0:
                        for name in ['t2_0', 't3_0', 't4_0', 'lut_0']:
                            data[name] = fitted[0][name]
                        mse[0], jac[0] = fitted[0]['mse'][0], fitted[0]['jacobian'][0]
                        continue
                    tables = {f't{depth}_{s}': [] for depth in (2, 3, 4)}
                    luts = []
                    for h in range(8):
                        objective = side_weights[:, h] * local_sigma[:, h] ** 2
                        book, code, lut = tree(z[:, h], objective)
                        luts.append(lut)
                        for depth in (2, 3, 4):
                            tables[f't{depth}_{s}'].append(book[f't{depth}'])
                        for depth in range(5):
                            recon = local_mu[:, h] + local_sigma[:, h] * lut[(1 << depth) - 1 + (code >> (4 - depth))]
                            error = (recon - x[:, s, h]) ** 2
                            mse[s, h, :, depth] = error.mean((0, 1))
                            denominator = weights[s][:, h].sum((0, 1)).clip(1e-30)
                            jac[s, h, :, depth] = (weights[s][:, h] * error).sum((0, 1)) / denominator
                    data.update({name: np.stack(parts) for name, parts in tables.items()})
                    data[f'lut_{s}'] = np.stack(luts)
                data.update(mse=mse, jacobian=jac)
                if not all(np.isfinite(array).all() for array in data.values()):
                    raise ValueError(f'Nonfinite fitted asset at layer {layer}, E{e} B{b} R{r}')
                name = f'E{e}_B{b}_R{r}_layer{layer:02}.npz'
                path = ROOT / 'assets' / name
                temp = path.with_suffix('.tmp.npz')
                np.savez_compressed(temp, **data)
                os.replace(temp, path)
                outputs[name] = sha(path)
                fitted[e] = data
                training.append(dict(encoding=e, basis=b, reconstruction=r,
                                     negative_marginals=int((np.diff(mse, axis=-1) > 0).sum()),
                                     increasing_gain_pairs=int((np.diff(-np.diff(mse, axis=-1), axis=-1) > 0).sum()),
                                     arrays_bytes={key: array.nbytes for key, array in data.items()}))
    atomic(marker, dict(fingerprint=fingerprint, identity=identity, files=outputs, training=training))
    return dict(layer=layer, assets=len(outputs), verified=True)


def defaultdict_arrays(paths, layer):
    values = {name: [] for name in ('x', 'q', 'p', 'o')}
    for path in paths:
        with np.load(path) as archive:
            for name in values:
                values[name].append(archive[f'{name}{layer}'].astype(np.float32))
    return {name: np.concatenate(parts) for name, parts in values.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers', type=int, nargs='+', default=list(range(36)))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    (ROOT / 'assets').mkdir(exist_ok=True)
    for path in sorted((ROOT / 'calibration').glob('*.npz')):
        assert sha(path) == json.loads(path.with_suffix('.json').read_text())['sha256']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(fit_layer, layer) for layer in args.layers]
        for task in as_completed(tasks):
            result = task.result()
            status('assets_fitted', **result)


if __name__ == '__main__':
    main()
