"""Load only the metadata used by the selected controller."""
import numpy as np
import torch
from common import ROOT

SHARED_HADAMARD = {}


def load_assets(identity, layer, controller, representation='S0', device='cuda'):
    with np.load(ROOT / 'assets' / f'{identity}_layer{layer:02}.npz') as archive:
        sides = []
        b = int(identity.split('_')[1][1:])
        for side in range(2):
            def convert(name, part=None):
                values = archive[name] if part is None else archive[name][part]
                return torch.tensor(values, device=device).contiguous()
            basis = None
            if b == 1:
                key = str(device)
                if key not in SHARED_HADAMARD:
                    SHARED_HADAMARD[key] = convert('basis')
                basis = SHARED_HADAMARD[key]
            elif b == 2:
                basis = convert('basis', side)
            asset = dict(mu=convert('mu', side), sigma=convert('sigma', side),
                         basis=None if basis is None else basis.float(),
                         tree=[convert(f't{depth}_{side}').float() for depth in (2, 3, 4)],
                         lut=convert(f'lut_{side}'))
            if controller != 'C0':
                curve = convert('jacobian' if controller == 'C3' else 'mse', side)
                if representation == 'S0':
                    asset['curve'] = curve
                elif representation in ('S1', 'S2'):
                    gains = curve[..., :-1] - curve[..., 1:]
                    asset['gains'] = gains.half() if representation == 'S2' else gains
                    if not torch.isfinite(asset['gains']).all():
                        raise ValueError('Curve gain overflow')
                else:
                    raise ValueError(representation)
            if controller == 'C2':
                asset['energy'] = convert('energy', side)
            sides.append(asset)
    return sides
