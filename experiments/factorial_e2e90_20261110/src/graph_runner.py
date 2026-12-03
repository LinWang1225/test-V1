"""Native vLLM FULL_DECODE_ONLY, recaptured by configuration/context bucket."""
import os
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import importlib.util
from collections import Counter
import time
import uuid
import torch
from common import ROOT, PARENT, MODEL, MANIFEST, GENERATION, verify_upstream, status
from native_backend import diagnostics


class Runner:
    def __init__(self, use_graph=True):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.upstream = verify_upstream()
        from graph_backend import install, STATE
        install()
        self.state = STATE
        self.use_graph = use_graph
        from vllm import LLM
        self.llm = LLM(model=str(MODEL), dtype='float16', kv_cache_dtype='auto',
                       max_model_len=40960, block_size=128, max_num_seqs=1,
                       max_num_batched_tokens=512,
                       kv_cache_memory_bytes=36 * 2 * 8 * 128 * 2 * (40960 + 128),
                       gpu_memory_utilization=.8, enable_prefix_caching=False,
                       enable_chunked_prefill=True, distributed_executor_backend='uni',
                       async_scheduling=False, seed=GENERATION['seed'], generation_config='vllm',
                       attention_config=dict(backend='FLASH_ATTN'), enforce_eager=not use_graph,
                       compilation_config=dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY' if use_graph else 'NONE',
                                               cudagraph_capture_sizes=[1]), disable_log_stats=True)
        self.engine = self.llm.llm_engine
        self.tokenizer = self.llm.get_tokenizer()
        worker = self.engine.model_executor.driver_worker.worker
        self.model_runner = worker.model_runner
        pool = self.engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
        self.usable_tokens = (pool.num_gpu_blocks - 1) * 128
        assert self.usable_tokens >= 40960
        self.model_classes = sorted({type(m).__module__ + '.' + type(m).__name__
                                     for m in self.model_runner.model.modules() if 'qwen3' in type(m).__module__})
        assert self.model_classes and all(name.startswith('vllm.') for name in self.model_classes)
        spec = importlib.util.spec_from_file_location('frozen_response_split', PARENT / 'src/sampling.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.response = module.split_response
        self.dirty = False
        self.capture_seconds = 0.

    def configure(self, identity=None, controller='C0', budget=3, uniform=None,
                  representation='S0', diagnostics=False):
        if self.engine.has_unfinished_requests():
            raise RuntimeError('Cannot change a live configuration')
        st = self.state
        previous = (st.identity, st.controller, st.budget, st.uniform, st.representation)
        current = (identity, controller, budget, uniform, representation)
        self.dirty |= previous != current
        st.identity, st.controller, st.budget, st.uniform, st.representation = current
        st.diagnostics = diagnostics

    def prepare_bucket(self, length):
        st = self.state
        bucket = min(40960, max(128, 1 << (max(length, 1) - 1).bit_length()))
        changed = bucket != st.workcap
        st.workcap = bucket
        for impl in st.impls.values():
            impl.core.workcap = bucket
        if not self.use_graph:
            self.dirty = False
            return
        if self.dirty or (changed and st.identity is not None):
            from vllm.compilation.cuda_graph import CUDAGraphWrapper
            st.active_device.zero_()
            phase, active = st.phase, st.active
            st.phase, st.active = 'decode', False
            CUDAGraphWrapper.clear_all_graphs()
            started = time.perf_counter()
            self.model_runner.capture_model()
            torch.cuda.synchronize()
            self.capture_seconds += time.perf_counter() - started
            st.captures += 1
            st.phase, st.active = phase, active
            self.dirty = False

    @torch.inference_mode()
    def generate(self, row, validation_max_tokens=None, probe_positions=(1, 8, 32, 64)):
        if 'source_row' in row:
            raise ValueError('Scoring references must not enter inference')
        st = self.state
        st.active_device.zero_()
        self.prepare_bucket(row['input_tokens'] + 1)
        st.active, st.phase = True, 'prefill'
        st.prompt_tokens = row['input_tokens']
        limit = MANIFEST['native_context_length'] - row['input_tokens']
        if validation_max_tokens is not None:
            limit = min(limit, validation_max_tokens)
        from vllm import SamplingParams
        params = SamplingParams(temperature=GENERATION['temperature'], top_p=GENERATION['top_p'],
                                top_k=GENERATION['top_k'], min_p=GENERATION['min_p'], seed=row['sampling_seed'],
                                max_tokens=limit, stop_token_ids=MANIFEST['eos_token_ids'], ignore_eos=False)
        execution = uuid.uuid4().hex
        self.engine.add_request('graph-' + execution, dict(prompt_token_ids=row['input_ids']), params)
        remaining, steps, finished = row['input_tokens'], 0, None
        records, modes = [], Counter()
        started = time.perf_counter()
        decode_started = None
        while self.engine.has_unfinished_requests():
            st.phase = 'prefill' if remaining else 'decode'
            st.final_prefill = 0 < remaining <= 512
            st.length = row['input_tokens'] + steps + 1
            if remaining:
                st.active_device.zero_()
            else:
                if decode_started is None:
                    decode_started = time.perf_counter()
                self.prepare_bucket(st.length)
                st.active_device.fill_(1)
            st.scheduled = 0
            outputs = self.engine.step()
            assert st.scheduled > 0
            if remaining:
                assert st.scheduled <= remaining
                remaining -= st.scheduled
            else:
                assert st.scheduled == 1
                steps += 1
                modes[st.last_graph_mode] += 1
                if self.use_graph and 'FULL' not in st.last_graph_mode:
                    raise RuntimeError(f'Decode silently fell back from CUDA Graph: {st.last_graph_mode}')
                if st.identity is not None:
                    implementations = [st.impls[index] for index in range(36)]
                    if st.diagnostics:
                        # One batched copy outside the graph; raw values never
                        # enter the controller or graph risk calculations.
                        latest = torch.stack([impl.core.latest_kv for impl in implementations]).cpu()
                        for index, impl in enumerate(implementations):
                            impl.reference[:, :, st.length - 1:st.length].copy_(latest[index])
                    if steps in probe_positions:
                        torch.cuda.synchronize()
                        for impl in implementations:
                            impl.core.sample_timing()
                            if st.diagnostics:
                                rec = diagnostics(impl.core, impl.core.latest_q, impl.reference, impl.core.latest_output)
                                rec['layer'] = impl.index
                                records.append(rec)
                if steps % 64 == 0:
                    status('graph_live_generation', case_id=row['case_id'], generated_tokens=steps + 1,
                           graph_mode=st.last_graph_mode, work_capacity=st.workcap)
            for out in outputs:
                if out.finished:
                    finished = out
        torch.cuda.synchronize()
        st.active_device.zero_()
        st.active = False
        assert finished is not None and remaining == 0
        output = finished.outputs[0]
        ids = list(output.token_ids)
        assert len(ids) in (steps, steps + 1)
        layers, aggregate = {}, None
        if st.identity is not None:
            assert set(st.impls) == set(range(36))
            expected = 8 * 128 * (steps * row['input_tokens'] + steps * (steps + 1) // 2)
            for index, impl in st.impls.items():
                report = impl.core.report()
                assert report['calls'] == steps and report['n'] == row['input_tokens'] + steps
                assert report['elements'] == [expected] * 2
                if st.uniform is None:
                    assert all(bits <= st.budget * expected for bits in report['payload_bits'])
                else:
                    assert report['payload_bits'] == [st.uniform * expected] * 2
                layers[index] = report
            hist = torch.tensor([r['hist'] for r in layers.values()]).sum(0)
            elements, bits = hist.sum(1), (hist * torch.arange(5)).sum(1)
            tensors = [t for impl in st.impls.values() for a in impl.core.assets for t in a.values() if isinstance(t, torch.Tensor)]
            tensors += [t for impl in st.impls.values() for a in impl.core.assets for t in a['tree']]
            resident = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())
            aggregate = dict(K_V_payload_bits=bits.tolist(), K_V_elements=elements.tolist(),
                             K_V_mean_bits=(bits.double() / elements.clamp_min(1)).tolist(), depth_element_counts=hist.tolist(),
                             active_global_resident_bytes=resident,
                             local_capacity_bytes=sum(r['local_capacity_bytes'] for r in layers.values()),
                             metadata_update_write_bytes=sum(r['metadata_update_write_bytes'] for r in layers.values()),
                             decision_metadata_read_bytes=sum(r['decision_metadata_read_bytes'] for r in layers.values()),
                             modeled_payload_plus_metadata_read_bits=sum(r['modeled_payload_plus_metadata_read_bits'] for r in layers.values()),
                             cost_scope=next(iter(layers.values()))['total_cost_scope'])
        reason = 'eos' if output.finish_reason == 'stop' else 'validation_limit' if validation_max_tokens else 'native_context_limit'
        return dict(index=row['index'], parent_index=row['parent_index'], case_id=row['case_id'], dataset=row['dataset'],
                    input_tokens=row['input_tokens'], input_ids_sha256=row['input_ids_sha256'], sampling_seed=row['sampling_seed'],
                    generation_config=GENERATION, generated_ids=ids, generated_tokens=len(ids), **self.response(self.tokenizer, ids),
                    finish_reason=reason, natural_completion=reason == 'eos', native_finish_reason=output.finish_reason,
                    native_stop_reason=output.stop_reason, input_truncated=False, artificial_output_limit=validation_max_tokens,
                    native_context_length=40960, usable_kv_tokens=self.usable_tokens,
                    method=dict(identity=st.identity, controller=st.controller, budget=st.budget, uniform=st.uniform, representation=st.representation),
                    backend='native vLLM FULL_DECODE_ONLY' if self.use_graph else 'native vLLM graph-compatible eager reference',
                    vllm_model_classes=self.model_classes, upstream_audit=self.upstream, decode_steps=steps,
                    decode_graph_modes=dict(modes), layer_dispatch=layers, aggregate=aggregate, diagnostics=records,
                    graph_capture_count=st.captures, graph_capture_seconds=self.capture_seconds,
                    execution_id=execution, prefill='Matched native FP16 FlashAttention; compressed cache ready before decode',
                    physical_traffic=dict(status='not_measured', performance_claims=False),
                    elapsed_seconds=time.perf_counter() - started,
                    decode_elapsed_seconds=0 if decode_started is None else time.perf_counter() - decode_started)

    def close(self):
        self.engine.model_executor.shutdown()
        import torch.distributed as distributed
        if distributed.is_initialized():
            distributed.destroy_process_group()
