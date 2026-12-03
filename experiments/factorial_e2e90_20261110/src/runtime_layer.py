"""Eager algorithm reference: matched reconstruction and dynamic integer reads.

K units: one transformed channel of a 128-token page in a KV head.
V units: one 128-channel token vector in a KV head. Budgets apply separately
per layer and decode query; partial K pages are charged actual element counts.
The uint8 code store simulates prefix reads; it is not a bit-plane deployment.
"""
import math
import time
import torch
from allocation import allocate, histogram, from_gains
from aligned_kernels import encode as encode_tail, score, value


def encode_words(z, tree):
    word = (z[..., None] > tree[0][:, None, None]).sum(-1)
    for threshold in tree[1:]:
        cut = threshold.gather(1, word.flatten(1)).reshape_as(word)
        word = word * 2 + (z > cut)
    return word.to(torch.uint8)


def curve(asset):
    return asset['curve'] if 'curve' in asset else from_gains(asset['gains'].float())


class Layer:
    def __init__(self, assets, reconstruction, controller, budget=3, uniform=None, capacity=40960):
        self.assets, self.r, self.controller = assets, reconstruction, controller
        self.budget, self.uniform, self.cap = budget, uniform, capacity
        self.device = assets[0]['mu'].device
        assert capacity % 128 == 0 and budget in (2, 3)
        assert uniform is None or uniform in range(5)
        self.rows = torch.arange(128, device=self.device)
        self.sides = []
        for s in range(2):
            group = 32 if reconstruction == 3 and s == 1 else 128
            self.sides.append(dict(
                code=torch.empty((8, capacity, 128), device=self.device, dtype=torch.uint8),
                mu=torch.zeros((8, capacity // group, 128) if reconstruction >= 2 else (1, 1, 1), device=self.device, dtype=torch.float16),
                sigma=torch.ones((8, capacity // group, 128) if reconstruction >= 1 else (1, 1, 1), device=self.device, dtype=torch.float16),
                raw=torch.zeros((8, 128, 128), device=self.device, dtype=torch.float32),
                ratio=torch.ones((8, capacity // 128, 128) if controller == 'C2' else (1, 1, 1), device=self.device, dtype=torch.float16),
                group=group))
        self.scores = torch.full((32, capacity), -float('inf'), device=self.device)
        self.depths = [torch.zeros((8, capacity // 128, 128), device=self.device, dtype=torch.uint8),
                       torch.zeros((8, capacity), device=self.device, dtype=torch.uint8)]
        self.hist = torch.zeros((2, 5), device=self.device, dtype=torch.int64)
        self.ideal = torch.tensor([1., .25, .0625, .015625, .00390625], device=self.device)
        self.calls, self.n, self.reencoded_elements = 0, 0, [0, 0]
        self.metadata_writes, self.decision_reads = 0, 0
        self.decode_metadata_reads, self.basis_operand_reads, self.selection_reads = 0, 0, 0
        self.allocation_enqueue_seconds = 0.
        self.allocation_gpu_ms = []

    def rotate(self, x, side, inverse=False):
        basis = self.assets[side]['basis']
        if basis is None:
            return x.float()
        return x.float() @ (basis.transpose(-1, -2) if inverse else basis)

    def normalization(self, values, side):
        asset, state = self.assets[side], self.sides[side]
        n, g = values.shape[1], state['group']
        groups = math.ceil(n / g)
        padded = torch.nn.functional.pad(values, (0, 0, 0, groups * g - n)).reshape(8, groups, g, 128)
        lengths = (n - torch.arange(groups, device=self.device) * g).clamp(1, g)
        valid = torch.arange(g, device=self.device)[None] < lengths[:, None]
        mean = padded.sum(2) / lengths[None, :, None]
        variance = torch.where(valid[None, :, :, None], (padded - mean[:, :, None]).square(), 0).sum(2) / lengths[None, :, None]
        gm, gs = asset['mu'].float()[:, None], asset['sigma'].float()[:, None]
        if self.r == 0:
            mu, sigma = gm.expand_as(mean), gs.expand_as(mean)
        elif self.r == 1:
            alpha = ((variance + (mean - gm).square()).sqrt() / gs).clamp(1e-4, 65504).half().float()
            mu, sigma = gm.expand_as(mean), gs * alpha
            state['sigma'][:, :groups].copy_(alpha.half())
        else:
            mu, sigma = mean.half().float(), variance.sqrt().clamp_min(1e-4).half().float()
            state['mu'][:, :groups].copy_(mu.half())
            state['sigma'][:, :groups].copy_(sigma.half())
        if not torch.isfinite(sigma).all() or not (sigma > 0).all():
            raise ValueError('Invalid local metadata')
        return mu.repeat_interleave(g, 1)[:, :n], sigma.repeat_interleave(g, 1)[:, :n]

    def initialize(self, k, v, already_rotated=False):
        n = k.shape[1]
        assert 0 < n <= self.cap
        self.hist.zero_()
        self.scores.fill_(-float('inf'))
        self.calls, self.n, self.reencoded_elements = 0, n, [0, 0]
        self.metadata_writes, self.decision_reads = 0, 0
        self.decode_metadata_reads, self.basis_operand_reads, self.selection_reads = 0, 0, 0
        self.allocation_enqueue_seconds, self.allocation_gpu_ms = 0., []
        for s, x in enumerate((k, v)):
            asset, state = self.assets[s], self.sides[s]
            rotated = x.float() if already_rotated else self.rotate(x, s)
            mu, sigma = self.normalization(rotated, s)
            state['code'][:, :n].copy_(encode_words((rotated - mu) / sigma, asset['tree']))
            state['raw'].zero_()
            tail = rotated[:, (n - 1) // 128 * 128:]
            state['raw'][:, :tail.shape[1]].copy_(tail)
            self.metadata_writes += (state['raw'].numel() + tail.numel()) * 4
            self.reencoded_elements[s] += 8 * n * 128
            groups = math.ceil(n / state['group'])
            self.metadata_writes += 8 * groups * 128 * 2 * (int(self.r >= 1) + int(self.r >= 2))
            if self.controller == 'C2':
                energy = (rotated - mu).square()
                padded = torch.nn.functional.pad(energy, (0, 0, 0, (-n) % 128)).reshape(8, -1, 128, 128)
                lengths = (n - torch.arange(padded.shape[1], device=self.device) * 128).clamp(1, 128)
                ratio = padded.sum(2) / lengths[None, :, None] / asset['energy'].float()[:, None].clamp_min(1e-20)
                state['ratio'][:, :ratio.shape[1]].copy_(ratio.clamp(0, 65504).half())
                self.metadata_writes += ratio.numel() * 2

    def update(self, x, n, side):
        asset, state = self.assets[side], self.sides[side]
        g = state['group']
        end, start = (n - 1) % 128 + 1, (n - 1) % 128 // g * g
        state['raw'][:, end - 1:end].copy_(self.rotate(x, side))
        arrived = state['raw'][:, start:end]
        gm, gs = asset['mu'].float(), asset['sigma'].float()
        if self.r == 0:
            mu, sigma = gm, gs
        else:
            # Use the same padded reduction length as initial encoding. Calling
            # mean() on a shorter slice can round across an FP16 scale boundary.
            padded = torch.nn.functional.pad(arrived, (0, 0, 0, g - arrived.shape[1]))
            valid = torch.arange(g, device=self.device) < arrived.shape[1]
            length = torch.tensor(arrived.shape[1], device=self.device, dtype=torch.int64)
            mean = padded.sum(1) / length
            variance = torch.where(valid[None, :, None], (padded - mean[:, None]).square(), 0).sum(1) / length
            group_index = (n - 1) // g
            if self.r == 1:
                alpha = ((variance + (mean - gm).square()).sqrt() / gs).clamp(1e-4, 65504).half()
                mu, sigma = gm, gs * alpha.float()
                state['sigma'][:, group_index].copy_(alpha)
            else:
                mu = mean.half().float()
                sigma = variance.sqrt().clamp_min(1e-4).half().float()
                state['mu'][:, group_index].copy_(mu.half())
                state['sigma'][:, group_index].copy_(sigma.half())
            self.metadata_writes += 8 * 128 * 2 * (1 + int(self.r >= 2))
        z = ((state['raw'] - mu[:, None]) / sigma[:, None]).contiguous()
        # Kernel writes only this token for R0, or all arrived tokens of the
        # active local group for R1/R2/R3. Closed groups remain immutable.
        encode_tail(z, state['code'], asset['tree'], torch.tensor(n, device=self.device, dtype=torch.int32), g, self.r)
        self.reencoded_elements[side] += 8 * 128 * (1 if self.r == 0 else end - start)
        self.metadata_writes += 8 * 128 * 4  # arrived FP32 staging vector
        if self.controller == 'C2':
            if self.r < 2:
                means = gm[:, None]
            else:
                indices = ((n - 1) // 128 * 128 + self.rows) // g
                means = state['mu'].index_select(1, indices).float()
            energy = (state['raw'][:, :end] - means[:, :end] if self.r >= 2 else state['raw'][:, :end] - means).square().mean(1)
            ratio = energy / asset['energy'].float().clamp_min(1e-20)
            state['ratio'][:, (n - 1) // 128].copy_(ratio.clamp(0, 65504).half())
            self.metadata_writes += ratio.numel() * 2

    def step(self, q, k, v, n, timed=False):
        assert n == self.n + 1 and n <= self.cap
        self.update(k, n, 0)
        self.update(v, n, 1)
        qr = self.rotate(q, 0)
        pages = math.ceil(n / 128)
        counts = (n - torch.arange(pages, device=self.device) * 128).clamp(1, 128)[None, :, None]
        budget = self.budget * 8 * n * 128
        started = time.perf_counter()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if timed else None
        if timed:
            events[0].record()
        if self.uniform is not None:
            bk = torch.full((8, pages, 128), self.uniform, device=self.device, dtype=torch.uint8)
        else:
            importance = qr.square().sum(1) / 128
            d = self.assets[0]['sigma'].float().square()[..., None] * self.ideal if self.controller == 'C0' else curve(self.assets[0])
            risk = importance[:, None, :, None] * d[:, None]
            if self.controller == 'C2':
                risk = risk * self.sides[0]['ratio'][:, :pages].float()[..., None]
            bk = allocate(risk * counts[..., None], counts, budget)
        self.depths[0].zero_()
        self.depths[0][:, :pages].copy_(bk)
        if timed:
            events[1].record()
        self.allocation_enqueue_seconds += time.perf_counter() - started
        length = torch.tensor(n, device=self.device, dtype=torch.int32)
        logits = score(qr.contiguous(), self.sides[0], self.assets[0], self.depths[0], length,
                       1 / math.sqrt(128), self.scores, self.r)
        prob = logits[:, :n].softmax(-1).reshape(8, 4, n)
        started = time.perf_counter()
        if timed:
            events[2].record()
        if self.uniform is not None:
            bv = torch.full((8, n), self.uniform, device=self.device, dtype=torch.uint8)
        else:
            importance = prob.square().sum(1)
            if self.controller == 'C0':
                d = self.assets[1]['sigma'].float().square().sum(-1)[:, None, None] * self.ideal
            else:
                cv = curve(self.assets[1])
                d = torch.einsum('hpc,hcb->hpb', self.sides[1]['ratio'][:, :pages].float(), cv).repeat_interleave(128, 1)[:, :n] if self.controller == 'C2' else cv.sum(1)[:, None]
            bv = allocate(importance[..., None] * d, torch.tensor(128, device=self.device), budget)
        self.depths[1].zero_()
        self.depths[1][:, :n].copy_(bv)
        if timed:
            events[3].record()
        self.allocation_enqueue_seconds += time.perf_counter() - started
        padded = torch.zeros((32, self.cap), device=self.device)
        padded[:, :n].copy_(prob.reshape(32, n))
        output = self.rotate(value(padded, self.sides[1], self.assets[1], self.depths[1], length, self.r), 1, True)
        self.hist[0].add_(histogram(bk, counts))
        self.hist[1].add_(histogram(bv, torch.tensor(128, device=self.device)))
        self.calls += 1
        self.n = n
        self.selection_reads += bk.numel() + bv.numel()
        # Declared compulsory parameter footprint per decode, counting each
        # shared group once and the full head LUT once; not DRAM traffic.
        for side, state in enumerate(self.sides):
            self.decode_metadata_reads += 8 * 31 * 2
            if self.r < 2:
                self.decode_metadata_reads += 8 * 128 * 4
            if self.r >= 1:
                self.decode_metadata_reads += 8 * math.ceil(n / state['group']) * 128 * 2 * (1 + int(self.r >= 2))
            basis = self.assets[side]['basis']
            if basis is not None:
                self.basis_operand_reads += 2 * basis.numel() * basis.element_size()
        if self.uniform is None:
            if self.controller == 'C0':
                self.decision_reads += 2 * 8 * 128 * 2
            else:
                self.decision_reads += sum((a['curve'] if 'curve' in a else a['gains']).numel() * (a['curve'] if 'curve' in a else a['gains']).element_size() for a in self.assets)
            if self.controller == 'C2':
                self.decision_reads += 2 * 8 * pages * 128 * 2
        if timed:
            events[-1].synchronize()
            self.allocation_gpu_ms.append(dict(call=self.calls, K_ms=events[0].elapsed_time(events[1]), V_ms=events[2].elapsed_time(events[3])))
        return output

    def reconstruct(self, side, depth=None):
        state, asset = self.sides[side], self.assets[side]
        n = self.n
        if depth is None:
            bits = self.depths[0].repeat_interleave(128, 1)[:, :n] if side == 0 else self.depths[1][:, :n, None].expand(8, n, 128)
            bits = bits.long()
        else:
            bits = torch.full((8, n, 128), depth, device=self.device, dtype=torch.int64)
        word = state['code'][:, :n].long()
        z = asset['lut'][torch.arange(8, device=self.device)[:, None, None], (1 << bits) - 1 + (word >> (4 - bits))].float()
        mu, sigma = asset['mu'].float()[:, None], asset['sigma'].float()[:, None]
        index = torch.arange(n, device=self.device) // state['group']
        if self.r >= 2:
            mu = state['mu'].index_select(1, index).float()
        if self.r >= 1:
            local = state['sigma'].index_select(1, index).float()
            sigma = sigma * local if self.r == 1 else local
        return mu + sigma * z

    def report(self):
        hist = self.hist.cpu()
        used = (hist * torch.arange(5)).sum(1)
        elements = hist.sum(1)
        tensors = [t for a in self.assets for t in a.values() if isinstance(t, torch.Tensor)]
        tensors += [t for a in self.assets for t in a['tree']]
        resident = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())
        local = sum(state[key].numel() * state[key].element_size() for state in self.sides for key in ('mu', 'sigma', 'raw', 'ratio'))
        return dict(calls=self.calls, n=self.n, hist=hist.tolist(), payload_bits=used.tolist(),
                    elements=elements.tolist(), mean_bits=(used.double() / elements.clamp_min(1)).tolist(),
                    encoded_elements_including_reencoding=self.reencoded_elements,
                    global_resident_bytes=resident, local_capacity_bytes=local,
                    metadata_update_write_bytes=self.metadata_writes,
                    decision_metadata_read_bytes=self.decision_reads,
                    reconstruction_metadata_read_footprint_bytes=self.decode_metadata_reads,
                    basis_operand_read_bytes=self.basis_operand_reads,
                    selection_index_read_bytes=self.selection_reads,
                    modeled_payload_plus_metadata_read_bits=int(used.sum()) + 8 * (self.decision_reads + self.decode_metadata_reads + self.basis_operand_reads + self.selection_reads),
                    total_cost_scope='Payload + compulsory shared decoder-parameter footprint + decision metadata + active uint8 depth indices + per-transform basis operands; global residence and writes reported separately; not physical DRAM',
                    selection_index_bytes=sum(d.numel() * d.element_size() for d in self.depths),
                    allocation_enqueue_seconds=self.allocation_enqueue_seconds,
                    allocation_gpu_timing_samples=self.allocation_gpu_ms,
                    representation='uint8 codewords, logical high-bit prefixes; no physical bit-plane claim')
