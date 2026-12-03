"""All 96 combinations at 2/3-bit budgets, with streaming boundary checks."""
from pathlib import Path
import argparse
import itertools
import json
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import gpu_lock, atomic, sha
from assets import load_assets
from runtime_layer import Layer, encode_words


def run_case(identity, controller, budget, layer):
    assets = load_assets(identity, layer, controller)
    core = Layer(assets, int(identity[-1]), controller, budget, capacity=384)
    fresh = Layer(assets, int(identity[-1]), controller, budget, capacity=384)
    generator = torch.Generator(device='cuda').manual_seed(20261110 + layer)
    # Large means, channel scales, and drift exercise local center and amplitude.
    k = torch.randn((8, 260, 128), generator=generator, device='cuda') * .7 + .25
    v = torch.randn((8, 260, 128), generator=generator, device='cuda') * .4 - .3
    k[:, 128:] *= 1.5
    v[:, 32:] += .7
    q = torch.randn((8, 4, 128), generator=generator, device='cuda')
    errors = []
    rotation_roundoff = 0.
    for start in [30, 126, 158, 254]:
        core.initialize(k[:, :start], v[:, :start])
        reference = [torch.empty_like(k), torch.empty_like(v)]
        for side, raw in enumerate((k, v)):
            reference[side][:, :start] = core.rotate(raw[:, :start], side)
        for n in [start + 1, start + 2, start + 3]:
            for side, raw in enumerate((k, v)):
                reference[side][:, n - 1:n] = core.rotate(raw[:, n - 1:n], side)
                batch_rotated = core.rotate(raw[:, :n], side)
                rotation_roundoff = max(rotation_roundoff, float((batch_rotated - reference[side][:, :n]).abs().max()))
            output = core.step(q, k[:, n - 1:n], v[:, n - 1:n], n)
            qr = core.rotate(q, 0)
            kd, vd = core.reconstruct(0), core.reconstruct(1)
            probability = (torch.einsum('hgd,htd->hgt', qr, kd) / (128 ** .5)).softmax(-1)
            expected = core.rotate(torch.einsum('hgt,htd->hgd', probability, vd), 1, True)
            error = float((expected - output).abs().max())
            assert torch.allclose(output, expected, atol=3e-4, rtol=2e-3), (identity, controller, n, error)
            # Different GEMM batch sizes can differ by FP32 roundoff. Compare
            # metadata/code versions using exactly the transformed KV that the
            # streaming encoder received, rather than re-rotating its history.
            fresh.initialize(reference[0][:, :n], reference[1][:, :n], already_rotated=True)
            # Live metadata updates must agree with a fresh encoding of only
            # already arrived KV, including unfinished 32/128-token groups.
            for side in range(2):
                assert torch.equal(core.sides[side]['code'][:, :n], fresh.sides[side]['code'][:, :n]), (identity, controller, n, side, 'codeword/metadata mismatch')
                assert torch.allclose(core.reconstruct(side, 4), fresh.reconstruct(side, 4), atol=3e-4, rtol=3e-4)
            report = core.report()
            assert all(bits <= budget * count for bits, count in zip(report['payload_bits'], report['elements']))
            assert report['elements'] == [8 * 128 * sum(range(start + 1, n + 1))] * 2
            errors.append(error)
    # All-zero payload is independent of every codeword value; compare fused
    # output after poisoning the store. Every token remains in the softmax.
    core.uniform = 0
    n = 259
    core.initialize(k[:, :n - 1], v[:, :n - 1])
    first = core.step(q, k[:, n - 1:n], v[:, n - 1:n], n)
    for side in core.sides:
        side['code'].bitwise_xor_(15)
    qr = core.rotate(q, 0)
    from aligned_kernels import score, value
    length = torch.tensor(n, device='cuda', dtype=torch.int32)
    scores = score(qr.contiguous(), core.sides[0], assets[0], core.depths[0], length, 1 / (128 ** .5), core.scores, core.r)
    prob = torch.zeros((32, 384), device='cuda')
    prob[:, :n] = scores[:, :n].softmax(-1)
    poisoned = core.rotate(value(prob, core.sides[1], assets[1], core.depths[1], length, core.r), 1, True)
    assert torch.equal(first, poisoned)
    assert core.report()['mean_bits'] == [0., 0.]
    # Uniform boundaries, including 1-bit and full4, count every actual element.
    for bit in (1, 4):
        core.uniform = bit
        core.initialize(k[:, :n - 1], v[:, :n - 1])
        result = core.step(q, k[:, n - 1:n], v[:, n - 1:n], n)
        assert torch.isfinite(result).all()
        assert core.report()['mean_bits'] == [float(bit)] * 2
    return dict(identity=identity, controller=controller, budget=budget, layer=layer,
                max_fused_abs_error=max(errors), streaming_boundary_calls=len(errors),
                batch_vs_stream_rotation_max_abs=rotation_roundoff,
                zero_payload_poison_invariant=True, uniform_bits_checked=[0, 1, 4])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers', type=int, nargs='+', default=[0, 35])
    args = parser.parse_args()
    lock = gpu_lock()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    expected = len(args.layers) * 192
    for layer, budget, e, b, r, c in itertools.product(args.layers, [2, 3], range(2), range(3), range(4), range(4)):
        identity = f'E{e}_B{b}_R{r}'
        results.append(run_case(identity, f'C{c}', budget, layer))
        atomic(ROOT / 'checks/layers_progress.json', dict(completed=len(results), expected=expected, layers=args.layers))
        if len(results) % 24 == 0:
            print('passed layer cases', len(results), flush=True)
    name = 'layers.json' if sorted(args.layers) == [0, 35] else 'layers_' + '_'.join(map(str, args.layers)) + '.json'
    atomic(ROOT / 'checks' / name, dict(passed=True, cases=results,
           scope='All 96 combinations at budgets 2/3 on layers 0/35; streamed local-group/page boundaries, fused attention, integer budgets and uniform 0/1/4 semantics',
           runtime_sha256=sha(ROOT / 'src/runtime_layer.py'), kernels_sha256=sha(ROOT / 'src/aligned_kernels.py')))
    lock.close()


if __name__ == '__main__':
    main()
