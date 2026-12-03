"""Whole-model CUDA Graph attention backend; no host reads in decode."""
import re
from types import SimpleNamespace
import torch
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from assets import load_assets
from graph_layer import Layer

STATE = SimpleNamespace(active=False, phase='decode', identity=None, controller='C0', budget=3,
                        uniform=None, representation='S0', impls={}, scheduled=0,
                        prompt_tokens=0, length=0, final_prefill=False, diagnostics=False,
                        capacity=40960, workcap=128, active_device=None, last_graph_mode=None,
                        decode_execution_modes=[], captures=0)


class GraphBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return GraphImpl


class GraphImpl(FlashAttentionImpl):
    def ensure(self, layer):
        index = int(re.search(r'layers\.(\d+)\.', layer.layer_name).group(1))
        identity = (STATE.identity, STATE.controller, STATE.budget, STATE.uniform, STATE.representation)
        if getattr(self, 'identity', None) != identity:
            if hasattr(self, 'core'):
                del self.core
            self.core = Layer(load_assets(STATE.identity, index, STATE.controller, STATE.representation),
                              int(STATE.identity[-1]), STATE.controller, STATE.budget, STATE.uniform,
                              STATE.capacity, active=STATE.active_device, workcap=STATE.workcap)
            self.identity, self.index = identity, index
        self.core.workcap = STATE.workcap
        STATE.impls[index] = self

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if STATE.identity is None or STATE.phase == 'prefill':
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        self.new_k = key[:1].reshape(1, 8, 128).permute(1, 0, 2)
        self.new_v = value[:1].reshape(1, 8, 128).permute(1, 0, 2)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return output.fill_(0)
        if STATE.identity is None:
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
        # During warmup and capture this path runs with active_device=0.
        # Live replays read the scheduler's persistent seq_lens device buffer.
        q = query[:1].reshape(8, 4, 128).float()
        result = self.core.step(q, self.new_k, self.new_v, attn_metadata.seq_lens[0])
        output[:1].reshape(8, 4, 128).copy_(result.to(query.dtype))
        return output


def install():
    if STATE.active_device is None:
        STATE.active_device = torch.zeros((), device='cuda', dtype=torch.int64)
    from vllm.v1.attention.backends.registry import register_backend, AttentionBackendEnum
    register_backend(AttentionBackendEnum.FLASH_ATTN, 'graph_backend.GraphBackend')
    from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
    from vllm.config import CUDAGraphMode
    original_dispatch = CudagraphDispatcher.dispatch
    def dispatch(self, *args, **kwargs):
        if STATE.active and STATE.phase == 'prefill':
            kwargs['valid_modes'] = {CUDAGraphMode.NONE}
        result = original_dispatch(self, *args, **kwargs)
        if STATE.active:
            STATE.last_graph_mode = str(result[0])
        return result
    CudagraphDispatcher.dispatch = dispatch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    original = GPUModelRunner.execute_model
    def execute(self, scheduler_output, *args, **kwargs):
        if STATE.active:
            STATE.scheduled = scheduler_output.total_num_scheduled_tokens
        return original(self, scheduler_output, *args, **kwargs)
    GPUModelRunner.execute_model = execute
