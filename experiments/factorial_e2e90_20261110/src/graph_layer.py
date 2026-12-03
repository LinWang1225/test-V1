"""Device-length CUDA Graph path, preserving the fixed integer allocator.

All live step state is on GPU. A device active flag makes warmup/capture read
only with respect to KV and accounting, so recapture preserves live requests.
Work shapes are fixed per context bucket; actual costs mask every padded unit.
"""
import math
import torch
from runtime_layer import Layer as EagerLayer, curve
from allocation import allocate, histogram
from aligned_kernels import score
from graph_kernels import store, value


class Layer(EagerLayer):
    def __init__(self, *args, active=None, workcap=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.active = active if active is not None else torch.ones((), device=self.device, dtype=torch.int64)
        self.workcap = workcap
        # Capture may occur before a real prefill. Every fake read stays finite.
        for state in self.sides:
            state['code'].zero_()
        self.count = torch.zeros((), device=self.device, dtype=torch.int64)
        self.length = torch.ones((), device=self.device, dtype=torch.int32)
        self.last_length = torch.zeros((), device=self.device, dtype=torch.int64)
        self.accounting = torch.zeros(8, device=self.device, dtype=torch.int64)
        self.latest_kv = torch.zeros((2, 8, 1, 128), device=self.device, dtype=torch.float16)
        self.latest_q = torch.zeros((8, 4, 128), device=self.device)
        self.latest_output = torch.zeros_like(self.latest_q)
        self.events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)]
        self.timing_samples = []
        self.tokens = torch.arange(self.cap, device=self.device)
        self.blocks = torch.arange(self.cap // 128, device=self.device)

    def initialize(self, *args, **kwargs):
        super().initialize(*args, **kwargs)
        self.count.zero_()
        self.accounting.zero_()
        self.last_length.fill_(self.n)
        self.timing_samples = []

    def update_graph(self, x, n, side):
        asset, state = self.assets[side], self.sides[side]
        g, active = state['group'], self.active
        row = ((n - 1) % 128).reshape(1).long()
        incoming = self.rotate(x, side)
        previous = state['raw'].index_select(1, row)
        state['raw'].index_copy_(1, row, torch.where(active > 0, incoming, previous))
        gm, gs = asset['mu'].float(), asset['sigma'].float()
        length = ((n - 1) % g + 1).long()
        if self.r == 0:
            mu, sigma = gm, gs
        else:
            part = ((n - 1) % 128 // g).reshape(1).long()
            grouped = state['raw'].reshape(8, 128 // g, g, 128).index_select(1, part).squeeze(1)
            valid = self.rows[:g] < length
            padded = torch.where(valid[None, :, None], grouped, 0)
            mean = padded.sum(1) / length
            variance = torch.where(valid[None, :, None], (padded - mean[:, None]).square(), 0).sum(1) / length
            index = ((n - 1) // g).reshape(1).long()
            if self.r == 1:
                alpha = ((variance + (mean - gm).square()).sqrt() / gs).clamp(1e-4, 65504).half()
                mu, sigma = gm, gs * alpha.float()
                old = state['sigma'].index_select(1, index)
                state['sigma'].index_copy_(1, index, torch.where(active > 0, alpha[:, None], old))
            else:
                mu, sigma = mean.half().float(), variance.sqrt().clamp_min(1e-4).half().float()
                for key, current in [('mu', mu), ('sigma', sigma)]:
                    old = state[key].index_select(1, index)
                    state[key].index_copy_(1, index, torch.where(active > 0, current[:, None].half(), old))
        z = ((state['raw'] - mu[:, None]) / sigma[:, None]).contiguous()
        store(z, state, asset, self.length, active, self.r)
        self.accounting[side].add_(active * 8 * 128 * (torch.ones_like(length) if self.r == 0 else length))
        self.accounting[2].add_(active * (8 * 128 * 4 + (0 if self.r == 0 else 8 * 128 * 2 * (1 + int(self.r >= 2)))))
        if self.controller == 'C2':
            end = (n - 1) % 128 + 1
            means = gm[:, None]
            if self.r >= 2:
                indices = ((n - 1) // 128 * 128 + self.rows) // g
                means = state['mu'].index_select(1, indices.long()).float()
            energy = torch.where((self.rows < end)[None, :, None], (state['raw'] - means).square(), 0).sum(1) / end
            ratio = (energy / asset['energy'].float().clamp_min(1e-20)).clamp(0, 65504).half()
            index = ((n - 1) // 128).reshape(1).long()
            old = state['ratio'].index_select(1, index)
            state['ratio'].index_copy_(1, index, torch.where(active > 0, ratio[:, None], old))
            self.accounting[2].add_(active * 8 * 128 * 2)

    def step(self, q, k, v, n):
        # No .item(), CPU branching on tensors, dynamic arange or host counters.
        self.length.copy_(n.reshape(()).clamp(1, self.cap).to(torch.int32))
        n = self.length.long()
        self.update_graph(k, n, 0)
        self.update_graph(v, n, 1)
        qr = self.rotate(q, 0)
        pages = self.workcap // 128
        counts = (n - self.blocks[:pages] * 128).clamp(0, 128)[None, :, None]
        valid = self.tokens[:self.workcap] < n
        cap = self.budget * 8 * n * 128
        self.events[0].record()
        if self.uniform is None:
            importance = qr.square().sum(1) / 128
            d = self.assets[0]['sigma'].float().square()[..., None] * self.ideal if self.controller == 'C0' else curve(self.assets[0])
            risk = importance[:, None, :, None] * d[:, None]
            if self.controller == 'C2':
                risk = risk * self.sides[0]['ratio'][:, :pages].float()[..., None]
            bk = allocate(risk * counts[..., None], counts, cap)
        else:
            bk = torch.full((8, pages, 128), self.uniform, device=self.device, dtype=torch.uint8)
        self.depths[0].zero_()
        self.depths[0][:, :pages].copy_(bk)
        self.events[1].record()
        logits = score(qr.contiguous(), self.sides[0], self.assets[0], self.depths[0], self.length,
                       1 / math.sqrt(128), self.scores, self.r)
        probability = torch.where(valid[None], logits[:, :self.workcap], -float('inf')).softmax(-1).reshape(8, 4, self.workcap)
        self.events[2].record()
        vcost = valid.long()[None] * 128
        if self.uniform is None:
            importance = probability.square().sum(1)
            if self.controller == 'C0':
                d = self.assets[1]['sigma'].float().square().sum(-1)[:, None, None] * self.ideal
            else:
                cv = curve(self.assets[1])
                d = torch.einsum('hpc,hcb->hpb', self.sides[1]['ratio'][:, :pages].float(), cv).repeat_interleave(128, 1) if self.controller == 'C2' else cv.sum(1)[:, None]
            bv = allocate(importance[..., None] * d, vcost, cap)
        else:
            bv = torch.full((8, self.workcap), self.uniform, device=self.device, dtype=torch.uint8)
        self.depths[1].zero_()
        self.depths[1][:, :self.workcap].copy_(bv)
        self.events[3].record()
        output = self.rotate(value(probability.reshape(32, self.workcap), self.sides[1], self.assets[1], self.depths[1], self.length, self.r), 1, True)
        active = self.active
        self.hist[0].add_(histogram(bk, counts) * active)
        self.hist[1].add_(histogram(bv, vcost) * active)
        self.count.add_(active)
        self.last_length.copy_(torch.where(active > 0, n, self.last_length))
        actual_pages = (n + 127) // 128
        self.accounting[6].add_(active * (8 * actual_pages * 128 + 8 * n))
        for side, state in enumerate(self.sides):
            reads = torch.ones_like(n) * (8 * 31 * 2 + (8 * 128 * 4 if self.r < 2 else 0))
            if self.r >= 1:
                reads += 8 * ((n + state['group'] - 1) // state['group']) * 128 * 2 * (1 + int(self.r >= 2))
            self.accounting[4].add_(active * reads)
            basis = self.assets[side]['basis']
            if basis is not None:
                self.accounting[5].add_(active * 2 * basis.numel() * basis.element_size())
        if self.uniform is None:
            if self.controller == 'C0':
                self.accounting[3].add_(active * 2 * 8 * 128 * 2)
            else:
                size = sum((a['curve'] if 'curve' in a else a['gains']).numel() * (a['curve'] if 'curve' in a else a['gains']).element_size() for a in self.assets)
                self.accounting[3].add_(active * size)
            if self.controller == 'C2':
                self.accounting[3].add_(active * 2 * 8 * actual_pages * 128 * 2)
        self.latest_kv[0].copy_(k)
        self.latest_kv[1].copy_(v)
        self.latest_q.copy_(q)
        self.latest_output.copy_(output)
        return output

    def sync_host(self):
        self.calls, self.n = int(self.count), int(self.last_length)

    def sample_timing(self):
        self.sync_host()
        self.timing_samples.append(dict(call=self.calls, K_ms=self.events[0].elapsed_time(self.events[1]),
                                        V_ms=self.events[2].elapsed_time(self.events[3])))

    def report(self):
        self.sync_host()
        result = super().report()
        counters = self.accounting.cpu().tolist()
        result['encoded_elements_including_reencoding'] = [base + extra for base, extra in zip(self.reencoded_elements, counters[:2])]
        for key, index in [('metadata_update_write_bytes', 2), ('decision_metadata_read_bytes', 3),
                           ('reconstruction_metadata_read_footprint_bytes', 4), ('basis_operand_read_bytes', 5),
                           ('selection_index_read_bytes', 6)]:
            result[key] += counters[index]
        result['modeled_payload_plus_metadata_read_bits'] = sum(result['payload_bits']) + 8 * sum(result[key] for key in [
            'decision_metadata_read_bytes', 'reconstruction_metadata_read_footprint_bytes', 'basis_operand_read_bytes', 'selection_index_read_bytes'])
        result['allocation_gpu_timing_samples'] = self.timing_samples
        result['allocation_enqueue_scope'] = 'Controller is inside the whole-model CUDA Graph replay'
        result['work_capacity'] = self.workcap
        return result
