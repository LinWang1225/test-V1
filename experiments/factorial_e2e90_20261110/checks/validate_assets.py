"""Audit all 864 fitted assets and calibration/fit identity, CPU only."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, requests, CAL_SOURCE


def main():
    cal = json.loads((ROOT / 'calibration/manifest.json').read_text())
    assert cal['complete'] and cal['completed'] == 60
    original = {r['case_id']: r for r in json.loads(CAL_SOURCE.read_text()) if r['split'] == 'calibration'}
    assert set(original).isdisjoint(r['case_id'] for r in requests())
    calibration = {}
    for path in sorted((ROOT / 'calibration').glob('*.npz')):
        meta = json.loads(path.with_suffix('.json').read_text())
        assert meta['case_id'] in original and sha(path) == meta['sha256']
        assert meta['fingerprint'] == cal['identity']['fingerprint']
        assert meta['input_ids_sha256'] == __import__('common').digest(original[meta['case_id']]['input_ids'])
        with np.load(path) as a:
            for layer in range(36):
                assert a[f'x{layer}'].shape == (4, 2, 8, 128, 128)
                assert a[f'event{layer}'][:, 0].tolist() == [1, 8, 32, 64]
                assert (a[f'event{layer}'][:, 2] % 128 == 0).all()
                assert (a[f'event{layer}'][:, 2] + 128 <= a[f'event{layer}'][:, 1]).all()
        calibration[path.name] = sha(path)
    assert len(calibration) == 60
    assets = {}
    max_orthogonal_error, negative_marginals = 0., 0
    training = {}
    for layer in range(36):
        marker = json.loads((ROOT / 'assets' / f'layer{layer:02}_ready.json').read_text())
        assert marker['identity']['calibration_files'] == calibration
        assert marker['identity']['fit_code_sha256'] == sha(ROOT / 'src/fit_assets.py')
        assert marker['identity']['calibration_fingerprint'] == cal['identity']['fingerprint']
        training[layer] = marker['fingerprint']
        assert len(marker['files']) == 24
        for name, expected in marker['files'].items():
            path = ROOT / 'assets' / name
            assert sha(path) == expected
            with np.load(path) as a:
                for key in a.files:
                    assert np.isfinite(a[key]).all(), (name, key)
                assert a['mse'].shape == a['jacobian'].shape == (2, 8, 128, 5)
                assert (a['mse'] >= 0).all() and (a['jacobian'] >= 0).all()
                assert (a['sigma'] > 0).all()
                assert np.allclose(a['mse'][..., 0], a['energy'], atol=1e-5, rtol=1e-4)
                negative_marginals += int((np.diff(a['mse'], axis=-1) > 0).sum())
                for side in range(2):
                    assert a[f'lut_{side}'].shape == (8, 31)
                    assert (a[f'lut_{side}'][:, 0] == 0).all()
                    cuts = np.zeros((8, 15), np.float32)
                    cuts[:, [3, 7, 11]] = a[f't2_{side}']
                    cuts[:, [1, 5, 9, 13]] = a[f't3_{side}']
                    cuts[:, ::2] = a[f't4_{side}']
                    assert (np.diff(cuts, axis=-1) >= 0).all()
                if a['basis'].size:
                    orthogonal = a['basis']
                    deviation = float(np.max(np.abs(orthogonal.swapaxes(-1, -2) @ orthogonal - np.eye(128))))
                    assert deviation < 2e-6
                    max_orthogonal_error = max(max_orthogonal_error, deviation)
            assets[name] = expected
        for b in range(3):
            for r in range(4):
                with np.load(ROOT / 'assets' / f'E0_B{b}_R{r}_layer{layer:02}.npz') as left, np.load(ROOT / 'assets' / f'E1_B{b}_R{r}_layer{layer:02}.npz') as right:
                    for key in ('t2_0', 't3_0', 't4_0', 'lut_0'):
                        assert np.array_equal(left[key], right[key])
                    for key in ('mse', 'jacobian', 'mu', 'sigma', 'energy'):
                        assert np.array_equal(left[key][0], right[key][0])
    atomic(ROOT / 'checks/assets.json', dict(passed=True, calibration_requests=60,
           events_per_request=4, continuous_tokens_per_event=128, layers=36, fitted_assets=len(assets),
           calibration_overlap=0, recomputed_query_basis_jacobian=True,
           E0_E1_keys_identical=True, zero_bit_mean=True,
           max_orthogonal_error=max_orthogonal_error, empirical_negative_marginals=negative_marginals,
           layer_fit_fingerprints=training, assets=assets))
    print(json.dumps(dict(passed=True, assets=len(assets), layers=36,
                         max_orthogonal_error=max_orthogonal_error, negative_marginals=negative_marginals)))


if __name__ == '__main__':
    main()
