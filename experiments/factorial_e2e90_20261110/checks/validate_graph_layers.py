"""Graph replay vs the identical uncaptured GPU algorithm, at changing lengths."""
from pathlib import Path
import itertools
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import gpu_lock, atomic, sha
from assets import load_assets
from graph_layer import Layer


def snapshots(core):
    tensors = [state[key] for state in core.sides for key in ('code', 'mu', 'sigma', 'raw', 'ratio')]
    tensors += [core.count, core.last_length, core.accounting, core.hist]
    return [value.clone() for value in tensors]


def run_case(identity, controller, layer):
    assets = load_assets(identity, layer, controller)
    live = torch.zeros((), device='cuda', dtype=torch.int64)
    core = Layer(assets, int(identity[-1]), controller, 3, capacity=384, workcap=384, active=live)
    reference = Layer(assets, int(identity[-1]), controller, 3, capacity=384, workcap=384)
    generator = torch.Generator(device='cuda').manual_seed(20261110 + layer)
    k = torch.randn((8, 260, 128), generator=generator, device='cuda') * .7 + .25
    v = torch.randn((8, 260, 128), generator=generator, device='cuda') * .4 - .3
    k[:, 128:] *= 1.5
    v[:, 32:] += .7
    q = torch.randn((8, 4, 128), generator=generator, device='cuda')
    knew, vnew = k[:, 128:129].clone(), v[:, 128:129].clone()
    ndevice = torch.tensor(129, device='cuda', dtype=torch.int32)
    core.initialize(k[:, :128], v[:, :128])
    before = snapshots(core)
    for _ in range(3):
        core.step(q, knew, vnew, ndevice)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = core.step(q, knew, vnew, ndevice)
    assert all(torch.equal(a, b) for a, b in zip(before, snapshots(core))), 'Warmup/capture changed KV or accounting'
    live.fill_(1)
    errors = []
    for start in [30, 126, 158, 254]:
        core.initialize(k[:, :start], v[:, :start])
        reference.initialize(k[:, :start], v[:, :start])
        for n in [start + 1, start + 2, start + 3]:
            ndevice.fill_(n)
            knew.copy_(k[:, n - 1:n])
            vnew.copy_(v[:, n - 1:n])
            expected = reference.step(q, knew, vnew, ndevice)
            graph.replay()
            torch.cuda.synchronize()
            core.sync_host()
            error = float((output - expected).abs().max())
            assert torch.equal(output, expected), (identity, controller, n, error)
            assert all(torch.equal(a, b) for a, b in zip(core.depths, reference.depths)), 'Frozen/different depth allocation'
            for side in range(2):
                for key in ('code', 'mu', 'sigma', 'raw', 'ratio'):
                    left, right = core.sides[side][key], reference.sides[side][key]
                    if key == 'code':
                        left, right = left[:, :n], right[:, :n]
                    elif key in ('mu', 'sigma') and left.numel() > 1:
                        groups = (n + core.sides[side]['group'] - 1) // core.sides[side]['group']
                        left, right = left[:, :groups], right[:, :groups]
                    elif key == 'ratio' and left.numel() > 1:
                        left, right = left[:, :(n + 127) // 128], right[:, :(n + 127) // 128]
                    assert torch.equal(left, right), (identity, n, side, key)
            qr, kd, vd = core.rotate(q, 0), core.reconstruct(0), core.reconstruct(1)
            prob = (torch.einsum('hgd,htd->hgt', qr, kd) / (128 ** .5)).softmax(-1)
            explicit = core.rotate(torch.einsum('hgt,htd->hgd', prob, vd), 1, True)
            assert torch.allclose(output, explicit, atol=3e-4, rtol=2e-3)
            report = core.report()
            assert report['calls'] == n - start
            assert report['elements'] == [8 * 128 * sum(range(start + 1, n + 1))] * 2
            assert all(bits <= 3 * count for bits, count in zip(report['payload_bits'], report['elements']))
            errors.append(error)
    return dict(identity=identity, controller=controller, layer=layer, calls_checked=len(errors),
                exact_output_depth_and_metadata_match=True, warmup_and_capture_preserve_state=True,
                max_graph_vs_eager_error=max(errors), budget=3)


def main():
    lock = gpu_lock()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    for layer, e, b, r, c in itertools.product([0, 35], range(2), range(3), range(4), range(4)):
        results.append(run_case(f'E{e}_B{b}_R{r}', f'C{c}', layer))
        if len(results) % 24 == 0:
            print('Graph layer cases passed', len(results), flush=True)
        atomic(ROOT / 'checks/graph_layers_progress.json', dict(completed=len(results), total=192))
    atomic(ROOT / 'checks/graph_layers.json', dict(passed=True, cases=results, budget=3,
           scope='All 96 configurations on layers 0/35; exact captured-vs-uncaptured output, depths, metadata and codewords under dynamic lengths; no 2-bit extension run',
           code_sha256={name: sha(ROOT / 'src' / name) for name in ['graph_layer.py', 'graph_kernels.py', 'allocation.py', 'runtime_layer.py']}))
    lock.close()


if __name__ == '__main__':
    main()
