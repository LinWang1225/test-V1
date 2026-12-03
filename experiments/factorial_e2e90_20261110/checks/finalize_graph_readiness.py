"""Freeze the graph implementation only after numerical, native and order gates."""
from pathlib import Path
import ast
import importlib.metadata
import json
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, digest, REPO, PARENT, MODEL, LEGACY


def main():
    names = ['assets', 'allocator', 'quality_io', 'representations', 'model_identity',
             'graph_native', 'graph_layers', 'query_replay', 'phase_order', 'graph_timing']
    reports = {name: json.loads((ROOT / 'checks' / f'{name}.json').read_text()) for name in names}
    assert all(report['passed'] for report in reports.values())
    assert reports['assets']['fitted_assets'] == 864 and reports['assets']['layers'] == 36
    native = reports['graph_native']
    assert len(native['all_96_configurations']) == 96 and len(native['stress']) == 21
    assert native['all_decode_steps_full_graph'] and native['live_bucket_crossing_preserves_KV_and_accounting']
    assert native['request_reset_deterministic'] and native['no_2bit_extension_run']
    # Native replay exercises these dependencies. Queue/phase/scoring entry
    # points are checked separately rather than attributed to the model test.
    execution_dependencies = ['common.py', 'assets.py', 'allocation.py', 'aligned_kernels.py',
                              'runtime_layer.py', 'native_backend.py', 'graph_layer.py',
                              'graph_kernels.py', 'graph_backend.py', 'graph_runner.py']
    for name in execution_dependencies:
        assert native['code_sha256']['src/' + name] == sha(ROOT / 'src' / name), name
    for row in native['all_96_configurations'] + native['stress']:
        assert sha(ROOT / row['result']) == row['result_sha256']
    assert len(reports['graph_layers']['cases']) == 192
    for name, expected in reports['graph_layers']['code_sha256'].items():
        assert sha(ROOT / 'src' / name) == expected
    assert reports['query_replay']['graph_layer_sha256'] == sha(ROOT / 'src/graph_layer.py')
    assert reports['phase_order']['phase_code_sha256'] == sha(ROOT / 'src/phase_order.py')
    assert reports['quality_io']['code_sha256'] == sha(ROOT / 'src/quality_io.py')
    assert reports['allocator']['code_sha256'] == reports['representations']['allocation_sha256'] == sha(ROOT / 'src/allocation.py')
    for path in (ROOT / 'src').glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run([sys.executable, str(ROOT / 'src/prepare_inputs.py'), '--check'], check=True)
    subprocess.run([sys.executable, str(ROOT / 'src/prepare_matrix.py')], check=True)
    config = json.loads((ROOT / 'experiment.json').read_text())
    config.update(status='validated_full_cuda_graph_ready', implementation='Native vLLM FULL_DECODE_ONLY; device-side KV update, dynamic integer controller and attention',
                  runtime_contract='runtime_contract.json', phase_order='phase_order.json', readiness='readiness.json',
                  formal_runs_started=False, primary_budget=3, extension_budget=2,
                  extension_gate='All 145 primary/control configurations must finish and officially score all 90 cases')
    atomic(ROOT / 'experiment.json', config)
    paths = [*(ROOT / 'src').glob('*.py'), *(ROOT / 'checks').glob('*.py'), *(ROOT / 'inputs').glob('*'),
             *(ROOT / 'assets').glob('*.npz'), *(ROOT / 'assets').glob('*ready.json'),
             ROOT / 'experiment.json', ROOT / 'runtime_contract.json', ROOT / 'phase_order.json', ROOT / 'run_matrix.csv',
             ROOT / 'preparation_validation.json']
    paths += [ROOT / 'checks' / f'{name}.json' for name in names]
    paths += [ROOT / 'checks/benchmark_graph.json', ROOT / 'checks/benchmark_eager.json']
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths) if path.is_file()}
    external = {str(MODEL / name): expected for name, expected in reports['model_identity']['files'].items()}
    upstream = json.loads((PARENT / 'source_baseline/manifest.json').read_text())
    external.update({str(Path(upstream['original_vllm_source']) / name): expected for name, expected in upstream['source_sha256'].items()})
    official = json.loads((LEGACY / 'vendor/official_sources.json').read_text())
    external.update({str(LEGACY / name): info['sha256'] for name, info in official.items() if name.startswith('vendor/')})
    for path in [LEGACY / 'src/score.py', LEGACY / 'vendor/official_sources.json']:
        external[str(path)] = sha(path)
    inference = {name: importlib.metadata.version(name) for name in ['torch', 'vllm', 'triton', 'numpy', 'transformers']}
    command = "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ['sympy','pylatexenc','rouge','jieba']}))"
    score = json.loads(subprocess.check_output([str(REPO / '.venv-eval/bin/python'), '-c', command], text=True))
    result = dict(passed=True, status='ready_for_full_graph_primary_3bit_runs', formal_runs_started=False,
                  total_cases=90, primary_dynamic_configs=96, primary_including_controls=145,
                  primary_case_generations_before_reuse=13050, cuda_graph_mode='FULL_DECODE_ONLY',
                  primary_budget=3, extension_budget=2,
                  execution_order=['primary_3bit_with_controls', 'extension_2bit_after_all_primary_scored'],
                  completed_checks=dict(fitted_assets=864, layers=36, graph_layer_cases=192,
                                        native_full_graph_configurations=96, native_stress_requests=21,
                                        live_bucket_crossing=True, state_reset=True, query_changes_live_allocation=True,
                                        direct_extension_entry_blocked=True, invalid_reuse_rejected=True),
                  representation_results={k: reports['representations'][k] for k in ['S1_changed_units', 'S2_changed_units', 'compared_units']},
                  graph_timing=reports['graph_timing']['summary'],
                  frozen_files=frozen, external_files=external,
                  environments=dict(inference=inference, score=score),
                  scopes=dict(native='Full 36-layer model decode graph including KV update, dynamic controller and attention; native FP16 prefill outside graph',
                              numerical='Bit-exact captured/uncaptured outputs, selected depths and arrived metadata/codewords in 192 dynamic-length layer fixtures',
                              timing='Matched same-code execution-mode probes; capture setup tracked separately; no packed-codec speedup claim',
                              physical='Uint8 logical prefix reference; real bit-plane and DRAM/throughput validation remain a separate phase'),
                  limitations=['90-case exploratory coverage panel; LongBench n=1..3 per subtask',
                               'Conditional Jacobian risk and integer allocator remain declared proxies/heuristics',
                               'Validation outputs have short limits under checks/ only; formal generation has the full native context boundary',
                               'No 2-bit extension or S1/S2 quality ablation is run before primary completion'])
    result['fingerprint'] = digest(result)
    atomic(ROOT / 'readiness.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ['frozen_files', 'external_files', 'scopes', 'limitations']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
