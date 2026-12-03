"""Graph-safe store gating and a value kernel with a bucketed probability stride."""
import torch
import triton as tr
import triton.language as tl
from aligned_kernels import _load


@tr.jit
def _store(Z, C, T2, T3, T4, N, ACTIVE, CAP: tl.constexpr,
           GROUP: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    h, t, d = i // 16384, i // 128 % 128, i % 128
    n = tl.load(N)
    page = (n - 1) // 128 * 128
    first = n - 1 if R == 0 else (n - 1) // GROUP * GROUP
    valid = (i < 8 * 128 * 128) & (page + t >= first) & (page + t < n) & (tl.load(ACTIVE) > 0)
    z = tl.load(Z + i, i < 8 * 128 * 128, other=0)
    a = (z > tl.load(T2 + h * 3)).to(tl.int32)
    a += (z > tl.load(T2 + h * 3 + 1)).to(tl.int32)
    a += (z > tl.load(T2 + h * 3 + 2)).to(tl.int32)
    a = a * 2 + (z > tl.load(T3 + h * 4 + a)).to(tl.int32)
    a = a * 2 + (z > tl.load(T4 + h * 8 + a)).to(tl.int32)
    tl.store(C + (h * CAP + page + t) * 128 + d, a.to(tl.uint8), valid)


@tr.jit
def _value(P, C, LUT, D, M, S, LM, LS, N, PART,
           CAP: tl.constexpr, PSTRIDE: tl.constexpr, GROUP: tl.constexpr,
           NG: tl.constexpr, R: tl.constexpr, SPLITS: tl.constexpr, B: tl.constexpr):
    qh, split = tl.program_id(0), tl.program_id(1)
    h, n = qh // 4, tl.load(N)
    span = tl.cdiv(n, 128 * SPLITS) * 128
    first, end = split * span, tl.minimum((split + 1) * span, n)
    c, rr = tl.arange(0, 128), tl.arange(0, B)
    acc = tl.full((128,), 0, tl.float32)
    for start in range(first, end, B):
        t = start + rr
        v = _load(C, LUT, D, M, S, LM, LS, t, c, h, n, CAP, GROUP, NG, R, 1)
        p = tl.load(P + qh * PSTRIDE + t, t < end, other=0)
        acc += tl.sum(v * p[:, None], axis=0)
    tl.store(PART + (qh * SPLITS + split) * 128 + c, acc)


def store(z, state, asset, n, active, r):
    _store[(tr.cdiv(z.numel(), 256),)](
        z, state['code'], *asset['tree'], n, active, state['code'].shape[1], state['group'], r, 256)


def value(probability, state, asset, depth, n, r):
    part = torch.empty((32, 8, 128), device=probability.device, dtype=torch.float32)
    _value[(32, 8)](probability, state['code'], asset['lut'], depth,
                    asset['mu'], asset['sigma'], state['mu'], state['sigma'], n, part,
                    state['code'].shape[1], probability.shape[1], state['group'],
                    state['sigma'].shape[1], r, 8, 64, num_warps=4)
    return part.sum(1).reshape(8, 4, 128)
