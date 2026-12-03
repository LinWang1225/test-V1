"""Runtime-only plugin; upstream vLLM source stays unchanged.

Matched FP16 prefill fills the prompt shadow cache. Initialize compressed KV
before the final prefill returns. Decode reads compressed codewords only.
Optional raw CPU copies are diagnostic instrumentation, never controller inputs.
"""
import re
from types import SimpleNamespace
import torch
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from assets import load_assets
from runtime_layer import Layer

STATE = SimpleNamespace(active=False, phase='prefill', identity=None, controller='C0', budget=3,
                        uniform=None, representation='S0', impls={}, scheduled=0,
                        prompt_tokens=0, length=0, final_prefill=False, diagnostics=False,
                        probe_positions={1, 8, 32, 64}, diagnostic_records=[], capacity=40960)


def diagnostics(core, query, reference, output):
    n = core.n
    k, v = (reference[s, :, :n].to(core.device).float() for s in range(2))
    qr = core.rotate(query, 0)
    kr, vr = core.rotate(k, 0), core.rotate(v, 1)
    exact_score = torch.einsum('hgd,htd->hgt', qr, kr) / (128 ** .5)
    exact_probability = exact_score.softmax(-1)
    exact_output = torch.einsum('hgt,htd->hgd', exact_probability, vr)
    rows = []
    for depth in [0, 1, 2, 3, 4, None]:
        kd, vd = core.reconstruct(0, depth), core.reconstruct(1, depth)
        score = torch.einsum('hgd,htd->hgt', qr, kd) / (128 ** .5)
        probability = score.softmax(-1)
        predicted_output = torch.einsum('hgt,htd->hgd', probability, vd)
        row = dict(depth='dynamic' if depth is None else depth,
                   K_mse=float((kd - kr).square().mean()), V_mse=float((vd - vr).square().mean()),
                   score_rmse=float((score - exact_score).square().mean().sqrt()),
                   softmax_mean_l1=float((probability - exact_probability).abs().sum(-1).mean()),
                   attention_output_rmse=float((predicted_output - exact_output).square().mean().sqrt()))
        if depth is None:
            explicit = core.rotate(predicted_output, 1, True)
            row['fused_vs_explicit_max_abs'] = float((explicit - output).abs().max())
            if not torch.allclose(explicit, output, atol=3e-4, rtol=2e-3):
                raise RuntimeError(f'Fused attention mismatch: {row}')
        rows.append(row)
    return dict(n=n, call=core.calls, rows=rows,
                scope='Current compressed trajectory, same live Q and pre-quantization arrived KV; diagnostics never enter allocation')


class FactorialBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return FactorialImpl


class FactorialImpl(FlashAttentionImpl):
    def ensure(self, layer):
        index = int(re.search(r'layers\.(\d+)\.', layer.layer_name).group(1))
        identity = (STATE.identity, STATE.controller, STATE.budget, STATE.uniform, STATE.representation)
        if getattr(self, 'identity', None) != identity:
            if hasattr(self, 'core'):
                del self.core
            assets = load_assets(STATE.identity, index, STATE.controller, STATE.representation)
            self.core = Layer(assets, int(STATE.identity[-1]), STATE.controller, STATE.budget,
                              STATE.uniform, STATE.capacity)
            self.identity = identity
            self.index = index
        STATE.impls[index] = self

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if not STATE.active or STATE.identity is None or STATE.phase == 'prefill':
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        self.new_k = key[:1].reshape(1, 8, 128).permute(1, 0, 2)
        self.new_v = value[:1].reshape(1, 8, 128).permute(1, 0, 2)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return output.fill_(0)
        if not STATE.active or STATE.identity is None:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata,
                                   output, output_scale, output_block_scale)
        self.ensure(layer)
        if STATE.phase == 'prefill':
            result = super().forward(layer, query, key, value, kv_cache, attn_metadata,
                                     output, output_scale, output_block_scale)
            if STATE.final_prefill:
                n = STATE.prompt_tokens
                tokens = torch.arange(n, device=query.device)
                physical = attn_metadata.block_table[0, tokens // 128].long()
                k = kv_cache[physical, 0, tokens % 128].permute(1, 0, 2).contiguous()
                v = kv_cache[physical, 1, tokens % 128].permute(1, 0, 2).contiguous()
                self.core.initialize(k, v)
                if STATE.diagnostics:
                    if not hasattr(self, 'reference'):
                        self.reference = torch.empty((2, 8, STATE.capacity, 128), dtype=torch.float16)
                    self.reference[0, :, :n].copy_(k.cpu())
                    self.reference[1, :, :n].copy_(v.cpu())
            return result
        if attn_metadata.max_query_len != 1:
            raise RuntimeError('Expected isolated single-query decode')
        n = STATE.length
        if int(attn_metadata.seq_lens[0]) != n:
            raise RuntimeError('Engine/controller KV length mismatch')
        q = query[:1].reshape(8, 4, 128).float()
        probe = self.core.calls + 1 in STATE.probe_positions
        if STATE.diagnostics:
            self.reference[0, :, n - 1:n].copy_(self.new_k.cpu())
            self.reference[1, :, n - 1:n].copy_(self.new_v.cpu())
        result = self.core.step(q, self.new_k, self.new_v, n, timed=probe)
        if STATE.diagnostics and probe:
            record = diagnostics(self.core, q, self.reference, result)
            record['layer'] = self.index
            STATE.diagnostic_records.append(record)
        output[:1].reshape(8, 4, 128).copy_(result.to(query.dtype))
        return output


def install():
    from vllm.v1.attention.backends.registry import register_backend, AttentionBackendEnum
    register_backend(AttentionBackendEnum.FLASH_ATTN, 'native_backend.FactorialBackend')
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    original = GPUModelRunner.execute_model
    def execute(self, scheduler_output, *args, **kwargs):
        if STATE.active:
            STATE.scheduled = scheduler_output.total_num_scheduled_tokens
        return original(self, scheduler_output, *args, **kwargs)
    GPUModelRunner.execute_model = execute
