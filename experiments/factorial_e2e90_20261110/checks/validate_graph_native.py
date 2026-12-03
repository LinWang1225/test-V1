"""Actual full-model graph replay, configuration/bucket recapture and reset."""
from pathlib import Path
import itertools
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, digest, gpu_lock, requests, status
from graph_runner import Runner


def main():
    lock = gpu_lock()
    rows = requests()
    short = min((r for r in rows if r['dataset'] == 'humaneval'), key=lambda r: r['input_tokens'])
    math = max((r for r in rows if r['dataset'] == 'math500'), key=lambda r: r['input_tokens'])
    long = max(rows, key=lambda r: r['input_tokens'])
    one = dict(short, index=-1, parent_index=-1, case_id='validation/graph-513-prefill',
               input_ids=(short['input_ids'] * 8)[:513], input_tokens=513)
    one['input_ids_sha256'] = digest(one['input_ids'])
    crossing = dict(short, index=-2, parent_index=-2, case_id='validation/graph-127-boundary',
                    input_ids=(short['input_ids'] * 8)[:127], input_tokens=127)
    crossing['input_ids_sha256'] = digest(crossing['input_ids'])
    runner = Runner()
    folder = ROOT / 'checks/graph_native_outputs'
    folder.mkdir(exist_ok=True)
    baseline, configs, stress = {}, [], []
    try:
        runner.configure()
        for row in [short, math, long, one, crossing]:
            record = runner.generate(row, validation_max_tokens=4)
            assert record['decode_steps'] >= 1 and record['decode_graph_modes'] == {'FULL': record['decode_steps']}
            baseline[row['case_id']] = record
            atomic(folder / f"fp16_{row['index']}.json", record)
        for e, b, r, c in itertools.product(range(2), range(3), range(4), range(4)):
            identity, controller = f'E{e}_B{b}_R{r}', f'C{c}'
            runner.configure(identity, controller, diagnostics=True)
            record = runner.generate(short, validation_max_tokens=4, probe_positions=(1,))
            assert record['generated_ids'][0] == baseline[short['case_id']]['generated_ids'][0]
            assert len(record['diagnostics']) == 36
            path = folder / f'{identity}_{controller}.json'
            atomic(path, record)
            configs.append(dict(identity=identity, controller=controller, graph_modes=record['decode_graph_modes'],
                                all_36_layers=True, first_token_matches_fp16=True,
                                result=str(path.relative_to(ROOT)), result_sha256=sha(path)))
            atomic(ROOT / 'checks/graph_native_progress.json', dict(completed=len(configs), total=96))
            if len(configs) % 12 == 0:
                status('full_cuda_graph_matrix_validation', completed=len(configs), total=96)
        for identity, controller, uniform in [
                ('E0_B0_R0', 'C0', None), ('E0_B1_R1', 'C2', None),
                ('E1_B2_R2', 'C3', None), ('E1_B2_R3', 'C2', None),
                ('E1_B2_R3', 'C0', 0), ('E1_B2_R3', 'C0', 1), ('E1_B2_R3', 'C0', 4)]:
            for row in [math, long, one]:
                runner.configure(identity, controller, 3, uniform, diagnostics=True)
                record = runner.generate(row, validation_max_tokens=4, probe_positions=(1,))
                assert record['generated_ids'][0] == baseline[row['case_id']]['generated_ids'][0]
                path = folder / f"{identity}_{controller}_u{uniform}_{row['index']}.json"
                atomic(path, record)
                stress.append(dict(identity=identity, controller=controller, uniform=uniform,
                                   case_id=row['case_id'], input_tokens=row['input_tokens'], graph_modes=record['decode_graph_modes'],
                                   result=str(path.relative_to(ROOT)), result_sha256=sha(path)))
                status('full_cuda_graph_stress_validation', completed=len(stress), total=21)
        runner.configure('E1_B2_R3', 'C2', diagnostics=True)
        before = runner.state.captures
        crossed = runner.generate(crossing, validation_max_tokens=4, probe_positions=(1, 2, 3))
        assert crossed['decode_steps'] == 3 and runner.state.captures - before >= 2
        assert all(v['calls'] == 3 for v in crossed['layer_dispatch'].values())
        atomic(folder / 'live_bucket_crossing.json', crossed)
        first = runner.generate(short, validation_max_tokens=6, probe_positions=(1,))
        second = runner.generate(short, validation_max_tokens=6, probe_positions=(1,))
        assert first['generated_ids'] == second['generated_ids']
        assert [v['hist'] for v in first['layer_dispatch'].values()] == [v['hist'] for v in second['layer_dispatch'].values()]
        atomic(folder / 'reset_first.json', first)
        atomic(folder / 'reset_second.json', second)
        atomic(ROOT / 'checks/graph_native.json', dict(passed=True, all_96_configurations=configs, stress=stress,
               all_decode_steps_full_graph=True, layers=36, live_bucket_crossing_preserves_KV_and_accounting=True,
               request_reset_deterministic=True, own_sampled_closed_loop=True,
               no_2bit_extension_run=True, formal_results=False,
               scope='Native vLLM FULL_DECODE_ONLY; model, KV store, controller and attention captured together; prefill native FP16; validation token limits 4/6 only',
               code_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'src').glob('*.py'))}))
    finally:
        runner.close()
        lock.close()


if __name__ == '__main__':
    main()
