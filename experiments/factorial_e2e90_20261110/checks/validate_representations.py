"""Paired S0/S1/S2 allocation on actual fitted curves; no task-quality claim."""
from pathlib import Path
import itertools
import sys
import torch
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from allocation import allocate, curve_representation
from common import atomic, sha


def main():
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(20261110)
    records = []
    overflow = 0
    for layer, e, b, r in itertools.product([0, 17, 35], range(2), range(3), range(4)):
        identity = f'E{e}_B{b}_R{r}'
        path = ROOT / 'assets' / f'{identity}_layer{layer:02}.npz'
        with np.load(path) as a:
            arrays = {name: torch.from_numpy(a[name].copy()) for name in ('mse', 'jacobian')}
        q2 = torch.rand((8, 128), generator=generator).square() / 128
        p2 = torch.rand((8, 257), generator=generator).square()
        local_ratio = .1 + 3 * torch.rand((8, 3, 128), generator=generator)
        for controller, budget, side in itertools.product(['C1', 'C2', 'C3'], [2, 3], [0, 1]):
            raw = arrays['jacobian' if controller == 'C3' else 'mse'][side]
            results = {}
            for representation in ('S0', 'S1', 'S2'):
                cv = curve_representation(raw, representation)
                if side == 0:
                    count = torch.tensor([128, 128, 1])[None, :, None]
                    risk = q2[:, None, :, None] * cv[:, None] * count[..., None]
                    if controller == 'C2':
                        risk = risk * local_ratio[..., None]
                else:
                    count = torch.tensor(128)
                    d = torch.einsum('hpc,hcb->hpb', local_ratio, cv).repeat_interleave(128, 1)[:, :257] if controller == 'C2' else cv.sum(1)[:, None]
                    risk = p2[..., None] * d
                cap = budget * 8 * 257 * 128
                depth = allocate(risk, count, cap)
                costs = torch.broadcast_to(count, depth.shape)
                assert int((depth.long() * costs).sum()) <= cap
                results[representation] = depth
            baseline = results['S0']
            records.append(dict(layer=layer, identity=identity, controller=controller, budget=budget, side=side,
                                units=baseline.numel(),
                                S1_changed_units=int((results['S1'] != baseline).sum()),
                                S2_changed_units=int((results['S2'] != baseline).sum())))
    summary = dict(passed=True, fixture_count=len(records),
                   S1_changed_units=sum(row['S1_changed_units'] for row in records),
                   S2_changed_units=sum(row['S2_changed_units'] for row in records),
                   compared_units=sum(row['units'] for row in records),
                   persistent_curve_bytes_per_layer={'S0': 40960, 'S1': 32768, 'S2': 16384},
                   absolute_error_anchors=0,
                   scope='CPU FP32 paired allocation using actual fitted curves on layers 0/17/35, all 24 E/B/R pairs, C1/C2/C3, ragged K units, and 2/3-bit caps; quality ablations remain separate',
                   caveat='Finite-precision ties may change allocation; conversion invariance is measured rather than presumed',
                   allocation_sha256=sha(ROOT / 'src/allocation.py'), cases=records)
    atomic(ROOT / 'checks/representations.json', summary)
    print({key: value for key, value in summary.items() if key != 'cases'})


if __name__ == '__main__':
    main()
