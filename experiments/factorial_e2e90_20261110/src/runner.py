"""Native scheduler and sampler; eager mode is the logical-cost reference."""
import os
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import importlib.util
import time
import uuid
import torch
from common import ROOT, PARENT, MODEL, MANIFEST, GENERATION, verify_upstream


class Runner:
    def __init__(self):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.upstream = verify_upstream()
        from native_backend import install, STATE
        install()
        self.state = STATE
        from vllm import LLM
        self.llm = LLM(model=str(MODEL), dtype='float16', kv_cache_dtype='auto',
                       max_model_len=40960, block_size=128, max_num_seqs=1,
                       max_num_batched_tokens=512,
                       kv_cache_memory_bytes=36 * 2 * 8 * 128 * 2 * (40960 + 128),
                       gpu_memory_utilization=.8, enable_prefix_caching=False,
                       enable_chunked_prefill=True, distributed_executor_backend='uni',
                       async_scheduling=False, seed=GENERATION['seed'], generation_config='vllm',
                       attention_config=dict(backend='FLASH_ATTN'), enforce_eager=True,
                       disable_log_stats=True)
        self.engine = self.llm.llm_engine
        self.tokenizer = self.llm.get_tokenizer()
        pool = self.engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
        self.usable_tokens = (pool.num_gpu_blocks - 1) * 128
        assert self.usable_tokens >= 40960
        model = self.engine.model_executor.driver_worker.worker.model_runner.model
        self.model_classes = sorted({type(module).__module__ + '.' + type(module).__name__
                                     for module in model.modules() if 'qwen3' in type(module).__module__})
        assert self.model_classes and all(name.startswith('vllm.') for name in self.model_classes)
        spec = importlib.util.spec_from_file_location('frozen_response_split', PARENT / 'src/sampling.py')
        response = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(response)
        self.response = response.split_response

    def configure(self, identity=None, controller='C0', budget=3, uniform=None,
                  representation='S0', diagnostics=False):
        if self.engine.has_unfinished_requests():
            raise RuntimeError('Cannot change a live request configuration')
        self.state.identity, self.state.controller = identity, controller
        self.state.budget, self.state.uniform = budget, uniform
        self.state.representation, self.state.diagnostics = representation, diagnostics

    @torch.inference_mode()
    def generate(self, row, validation_max_tokens=None, probe_positions=(1, 8, 32, 64)):
        # Only the answer-free inference schema is permitted at this boundary.
        if 'source_row' in row:
            raise ValueError('Scoring references must not enter generation')
        from vllm import SamplingParams
        st = self.state
        st.active, st.phase = True, 'prefill'
        st.prompt_tokens = row['input_tokens']
        st.diagnostic_records = []
        st.probe_positions = set(probe_positions)
        limit = MANIFEST['native_context_length'] - row['input_tokens']
        if validation_max_tokens is not None:
            limit = min(limit, validation_max_tokens)
        params = SamplingParams(temperature=GENERATION['temperature'], top_p=GENERATION['top_p'],
                                top_k=GENERATION['top_k'], min_p=GENERATION['min_p'],
                                seed=row['sampling_seed'], max_tokens=limit,
                                stop_token_ids=MANIFEST['eos_token_ids'], ignore_eos=False)
        execution = uuid.uuid4().hex
        self.engine.add_request('factorial-' + execution, dict(prompt_token_ids=row['input_ids']), params)
        remaining, decode_steps, finished = row['input_tokens'], 0, None
        started = time.perf_counter()
        while self.engine.has_unfinished_requests():
            st.phase = 'prefill' if remaining else 'decode'
            st.final_prefill = 0 < remaining <= 512
            st.length = row['input_tokens'] + decode_steps + 1
            st.scheduled = 0
            outputs = self.engine.step()
            assert st.scheduled > 0
            if remaining:
                assert st.scheduled <= remaining
                remaining -= st.scheduled
            else:
                assert st.scheduled == 1
                decode_steps += 1
            for output in outputs:
                if output.finished:
                    finished = output
        torch.cuda.synchronize()
        st.active = False
        assert finished is not None and remaining == 0
        output = finished.outputs[0]
        ids = list(output.token_ids)
        assert len(ids) in (decode_steps, decode_steps + 1)
        layers = {}
        aggregate = None
        if st.identity is not None:
            assert set(st.impls) == set(range(36))
            expected_elements = 8 * 128 * (decode_steps * row['input_tokens'] + decode_steps * (decode_steps + 1) // 2)
            for index, impl in st.impls.items():
                report = impl.core.report()
                assert report['calls'] == decode_steps and report['n'] == row['input_tokens'] + decode_steps
                assert report['elements'] == [expected_elements, expected_elements]
                if st.uniform is None:
                    assert all(bits <= st.budget * expected_elements for bits in report['payload_bits'])
                else:
                    assert report['payload_bits'] == [st.uniform * expected_elements] * 2
                layers[index] = report
            histogram = torch.tensor([entry['hist'] for entry in layers.values()], dtype=torch.int64).sum(0)
            elements = histogram.sum(1)
            bits = (histogram * torch.arange(5)).sum(1)
            tensors = []
            for impl in st.impls.values():
                tensors.extend(t for a in impl.core.assets for t in a.values() if isinstance(t, torch.Tensor))
                tensors.extend(t for a in impl.core.assets for t in a['tree'])
            unique_resident = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())
            aggregate = dict(K_V_payload_bits=bits.tolist(), K_V_elements=elements.tolist(),
                             K_V_mean_bits=(bits.double() / elements.clamp_min(1)).tolist(),
                             depth_element_counts=histogram.tolist(), active_global_resident_bytes=unique_resident,
                             local_capacity_bytes=sum(v['local_capacity_bytes'] for v in layers.values()),
                             metadata_update_write_bytes=sum(v['metadata_update_write_bytes'] for v in layers.values()),
                             decision_metadata_read_bytes=sum(v['decision_metadata_read_bytes'] for v in layers.values()),
                             modeled_payload_plus_metadata_read_bits=sum(v['modeled_payload_plus_metadata_read_bits'] for v in layers.values()),
                             cost_scope=next(iter(layers.values()))['total_cost_scope'])
        reason = 'eos' if output.finish_reason == 'stop' else 'validation_limit' if validation_max_tokens else 'native_context_limit'
        return dict(index=row['index'], parent_index=row['parent_index'], case_id=row['case_id'],
                    dataset=row['dataset'], input_tokens=row['input_tokens'],
                    input_ids_sha256=row['input_ids_sha256'], sampling_seed=row['sampling_seed'],
                    generation_config=GENERATION, generated_ids=ids, generated_tokens=len(ids),
                    **self.response(self.tokenizer, ids), finish_reason=reason, natural_completion=reason == 'eos',
                    native_finish_reason=output.finish_reason, native_stop_reason=output.stop_reason,
                    input_truncated=False, artificial_output_limit=validation_max_tokens,
                    native_context_length=40960, usable_kv_tokens=self.usable_tokens,
                    method=dict(identity=st.identity, controller=st.controller, budget=st.budget,
                                uniform=st.uniform, representation=st.representation),
                    backend='native vLLM eager algorithm reference', vllm_model_classes=self.model_classes,
                    upstream_audit=self.upstream, decode_steps=decode_steps, layer_dispatch=layers,
                    aggregate=aggregate,
                    diagnostics=st.diagnostic_records, execution_id=execution,
                    prefill='Matched native FP16 FlashAttention in every prompt chunk; compressed cache initialized before prefill returns',
                    physical_traffic=dict(status='not_measured', performance_claims=False),
                    elapsed_seconds=time.perf_counter() - started)

    def close(self):
        self.engine.model_executor.shutdown()
