"""Native FP16 calibration: contiguous 128-token pages and exact Q/P/O.

The original frozen calibration token IDs and greedy 64-step budget are kept.
No calibration answers or test prompts are supplied to the engine.
"""
import re
from types import SimpleNamespace
import torch
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from common import digest

STATE = SimpleNamespace(active=False, phase='prefill', position=0, case_id='', arrays={},
                        layers=set(), scheduled=0, positions=(1, 8, 32, 64))


class CalibrationBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return CalibrationImpl


class CalibrationImpl(FlashAttentionImpl):
    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        result = super().forward(layer, query, key, value, kv_cache, attn_metadata,
                                 output, output_scale, output_block_scale)
        if not STATE.active or STATE.phase != 'decode' or STATE.position not in STATE.positions:
            return result
        index = int(re.search(r'layers\.(\d+)\.', layer.layer_name).group(1))
        n = int(attn_metadata.seq_lens[0].item())
        tokens = torch.arange(n, device=query.device)
        physical = attn_metadata.block_table[0, tokens // 128].long()
        k = kv_cache[physical, 0, tokens % 128].permute(1, 0, 2).float()
        v = kv_cache[physical, 1, tokens % 128].permute(1, 0, 2).float()
        q = query[:1].reshape(8, 4, 128).float()
        probability = (torch.einsum('hgd,htd->hgt', q, k) * self.scale).softmax(-1)
        reference_output = torch.einsum('hgt,htd->hgd', probability, v)
        actual = result[:1].reshape(8, 4, 128).float()
        if not torch.allclose(actual, reference_output, atol=.02, rtol=.02):
            raise RuntimeError(f'Calibration page mapping/output mismatch at layer {index}')
        # Choose an aligned complete page from already arrived KV. Four pages
        # per request yield the original 128-samples/query budget's total mass
        # (four events x 128 contiguous tokens, with all fits using the same data).
        complete = n // 128
        if complete < 1:
            raise RuntimeError('Frozen calibration prompt unexpectedly shorter than one page')
        page = int(digest([20261110, STATE.case_id, index, STATE.position])[:16], 16) % complete
        start = page * 128
        arrays = {
            f'x{index}': torch.stack((k[:, start:start + 128], v[:, start:start + 128])),
            f'q{index}': q,
            f'p{index}': probability[..., start:start + 128],
            f'o{index}': reference_output,
        }
        for name, tensor in arrays.items():
            # Probabilities stay FP32: small probabilities must not underflow.
            dtype = torch.float32 if name.startswith('p') else torch.float16
            STATE.arrays.setdefault(name, []).append(tensor.to(dtype).cpu().numpy())
        STATE.arrays.setdefault(f'event{index}', []).append([STATE.position, n, start])
        STATE.layers.add(index)
        return result


def install():
    from vllm.v1.attention.backends.registry import register_backend, AttentionBackendEnum
    register_backend(AttentionBackendEnum.FLASH_ATTN, 'calibration_backend.CalibrationBackend')
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    original = GPUModelRunner.execute_model
    def execute(self, scheduler_output, *args, **kwargs):
        if STATE.active:
            STATE.scheduled = scheduler_output.total_num_scheduled_tokens
        return original(self, scheduler_output, *args, **kwargs)
    GPUModelRunner.execute_model = execute
