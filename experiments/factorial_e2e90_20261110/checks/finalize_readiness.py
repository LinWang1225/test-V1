"""Produce readiness only from completed, hash-consistent verification records."""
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
    checks = ['allocator', 'assets', 'layers_0', 'layers_35', 'native',
              'quality_io', 'representations', 'model_identity']
    reports = {}
    for name in checks:
        report = json.loads((ROOT / 'checks' / f'{name}.json').read_text())
        assert report['passed'], name
        reports[name] = report
    assert reports['assets']['fitted_assets'] == 864 and reports['assets']['layers'] == 36
    assert len(reports['layers_0']['cases']) == len(reports['layers_35']['cases']) == 192
    for name in ['layers_0', 'layers_35']:
        assert reports[name]['runtime_sha256'] == sha(ROOT / 'src/runtime_layer.py')
        assert reports[name]['kernels_sha256'] == sha(ROOT / 'src/aligned_kernels.py')
    assert len(reports['native']['all_96_configurations']) == 96
    assert len(reports['native']['stress']) == 21
    assert reports['native']['request_reset_deterministic']
    for relative, expected in reports['native']['code_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    assert reports['allocator']['code_sha256'] == sha(ROOT / 'src/allocation.py')
    assert reports['quality_io']['code_sha256'] == sha(ROOT / 'src/quality_io.py')
    assert reports['representations']['allocation_sha256'] == sha(ROOT / 'src/allocation.py')
    for row in reports['native']['all_96_configurations'] + reports['native']['stress']:
        assert sha(ROOT / row['result']) == row['result_sha256']
    for path in (ROOT / 'src').glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run([sys.executable, str(ROOT / 'src/prepare_inputs.py'), '--check'], check=True)
    subprocess.run([sys.executable, str(ROOT / 'src/prepare_matrix.py')], check=True)
    config = json.loads((ROOT / 'experiment.json').read_text())
    config.update(status='validated_ready_for_formal_runs', runtime_contract='runtime_contract.json',
                  readiness='readiness.json', formal_runs_started=False,
                  implementation='Native vLLM eager logical-cost reference; no CUDA graph or hardware performance claim',
                  calibration_recapture='Same 60 frozen requests and 64 decode queries; continuous 128-token pages replace 32 scattered tokens per event, equally for all combinations')
    atomic(ROOT / 'experiment.json', config)
    paths = [*(ROOT / 'src').glob('*.py'), ROOT / 'experiment.json', ROOT / 'runtime_contract.json',
             ROOT / 'run_matrix.csv', *(ROOT / 'inputs').glob('*'), ROOT / 'preparation_validation.json',
             *(ROOT / 'checks').glob('*.py'), *(ROOT / 'assets').glob('*ready.json'),
             *(ROOT / 'assets').glob('*.npz')]
    paths += [ROOT / 'checks' / f'{name}.json' for name in checks]
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths) if path.is_file()}
    external = {str(MODEL / name): expected for name, expected in reports['model_identity']['files'].items()}
    upstream = json.loads((PARENT / 'source_baseline/manifest.json').read_text())
    external.update({str(Path(upstream['original_vllm_source']) / name): expected for name, expected in upstream['source_sha256'].items()})
    official = json.loads((LEGACY / 'vendor/official_sources.json').read_text())
    external.update({str(LEGACY / name): info['sha256'] for name, info in official.items() if name.startswith('vendor/')})
    for path in [LEGACY / 'src/score.py', LEGACY / 'vendor/official_sources.json']:
        external[str(path)] = sha(path)
    inference_environment = {name: importlib.metadata.version(name) for name in ['torch', 'vllm', 'triton', 'numpy', 'transformers']}
    command = "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ['sympy','pylatexenc','rouge','jieba']}))"
    score_environment = json.loads(subprocess.check_output([str(REPO / '.venv-eval/bin/python'), '-c', command], text=True))
    readiness = dict(passed=True, status='ready_for_formal_90_case_runs',
                     formal_runs_started=False, total_cases=90, primary_dynamic_configs=96,
                     primary_including_controls=145, primary_case_generations_before_reuse=13050,
                     completed_checks=dict(calibration_requests=60, layers=36, fitted_assets=864,
                                           layer_budget_boundary_cases=384, native_dynamic_configs=96,
                                           native_stress_requests=21, request_reset=True,
                                           model_weights_and_tokenizer_hashed=True,
                                           pinned_official_scorers=True, invalid_reuse_rejected=True),
                     representation_results=dict(S1_changed_units=reports['representations']['S1_changed_units'],
                                                 S2_changed_units=reports['representations']['S2_changed_units'],
                                                 compared_units=reports['representations']['compared_units']),
                     scopes=dict(native='Eager native vLLM; actual 36-layer dispatch, independent sampled trajectories, full input prompts; validation outputs capped at 4 tokens, reset test at 6',
                                 reconstruction='All five depths and dynamic choices, fused-versus-explicit outputs, raw-arrived-KV diagnostic errors',
                                 metadata='Explicit logical read/residence/write accounting; matched-total-cost extra runs remain separate',
                                 physical='No packed bit planes, DRAM, deployment latency or throughput validation in this phase'),
                     limitations=['90-case coverage-oriented exploratory panel; LongBench subtask n=1..3',
                                  'Conditional Jacobian risk is a proxy, not an exact output-error bound',
                                  'Allocator is a measured heuristic on nonconvex or unequal-cost cases',
                                  'Historical short non-thinking calibration differs from long thinking evaluation',
                                  'Validation verifies implementation, not final task quality; formal evaluation and S1/S2 quality ablations have not run'],
                     frozen_files=frozen, external_files=external,
                     environments=dict(inference=inference_environment, score=score_environment))
    readiness['fingerprint'] = digest(readiness)
    atomic(ROOT / 'readiness.json', readiness)
    print(json.dumps({k: v for k, v in readiness.items() if k not in ('frozen_files', 'external_files', 'scopes', 'limitations')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
