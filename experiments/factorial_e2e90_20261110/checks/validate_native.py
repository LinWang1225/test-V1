"""Exercise the full 36-layer native vLLM closed loop, outside formal scores."""
from pathlib import Path
import itertools
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha, digest, gpu_lock, requests, status
from runner import Runner


def main():
    lock = gpu_lock()
    rows = requests()
    # A short real prompt makes exhaustive dispatch checks affordable. Separate
    # long and irregular-final-chunk fixtures exercise the native context path.
    short = min((r for r in rows if r['dataset'] == 'humaneval'), key=lambda r: r['input_tokens'])
    math = max((r for r in rows if r['dataset'] == 'math500'), key=lambda r: r['input_tokens'])
    long = max(rows, key=lambda r: r['input_tokens'])
    one = next((r for r in rows if r['input_tokens'] % 512 == 1), None)
    if one is None:
        one = dict(short, index=-1, parent_index=-1, case_id='validation/synthetic-513-token-prefill',
                   input_ids=(short['input_ids'] * 8)[:513], input_tokens=513)
        one['input_ids_sha256'] = digest(one['input_ids'])
    runner = Runner()
    output_folder = ROOT / 'checks/native_outputs'
    output_folder.mkdir(exist_ok=True)
    summary = []
    try:
        baselines = {}
        runner.configure()
        for row in [short, math, long, one]:
            result = runner.generate(row, validation_max_tokens=4)
            assert result['decode_steps'] >= 1
            baselines[row['case_id']] = result
            atomic(output_folder / f"fp16_{row['index']}.json", result)
        for e, b, r, c in itertools.product(range(2), range(3), range(4), range(4)):
            identity, controller = f'E{e}_B{b}_R{r}', f'C{c}'
            # Each answer is sampled from this configuration's own logits.
            runner.configure(identity, controller, diagnostics=True)
            result = runner.generate(short, validation_max_tokens=4, probe_positions=(1,))
            assert result['generated_ids'][0] == baselines[short['case_id']]['generated_ids'][0]
            assert len(result['layer_dispatch']) == 36 and len(result['diagnostics']) == 36
            path = output_folder / f'{identity}_{controller}_short.json'
            atomic(path, result)
            summary.append(dict(identity=identity, controller=controller, case_id=short['case_id'],
                                first_token_matches_fp16=True, native_layers=36, decode_steps=result['decode_steps'],
                                result_sha256=sha(path), result=str(path.relative_to(ROOT))))
            atomic(ROOT / 'checks/native_progress.json', dict(completed=len(summary), total=96))
            if len(summary) % 12 == 0:
                status('native_matrix_validation', completed=len(summary), total=96)
        stress = []
        for identity, controller, budget, uniform in [
                ('E0_B0_R0', 'C0', 3, None), ('E0_B1_R1', 'C2', 3, None),
                ('E1_B2_R2', 'C3', 2, None), ('E1_B2_R3', 'C2', 2, None),
                ('E1_B2_R3', 'C0', 3, 0), ('E1_B2_R3', 'C0', 3, 1),
                ('E1_B2_R3', 'C0', 3, 4)]:
            for row in [math, long, one]:
                runner.configure(identity, controller, budget, uniform, diagnostics=True)
                result = runner.generate(row, validation_max_tokens=4, probe_positions=(1,))
                assert result['generated_ids'][0] == baselines[row['case_id']]['generated_ids'][0]
                path = output_folder / f"{identity}_{controller}_b{budget}_u{uniform}_{row['index']}.json"
                atomic(path, result)
                stress.append(dict(identity=identity, controller=controller, budget=budget, uniform=uniform,
                                   case_id=row['case_id'], input_tokens=row['input_tokens'],
                                   result=str(path.relative_to(ROOT)), result_sha256=sha(path)))
                status('native_stress_validation', completed=len(stress), total=21)
        # A repeated request verifies per-request state reset, including local
        # statistics, codewords and the request-local native sampling generator.
        runner.configure('E1_B2_R3', 'C2', diagnostics=True)
        first = runner.generate(short, validation_max_tokens=6, probe_positions=(1,))
        second = runner.generate(short, validation_max_tokens=6, probe_positions=(1,))
        assert first['generated_ids'] == second['generated_ids']
        assert [v['hist'] for v in first['layer_dispatch'].values()] == [v['hist'] for v in second['layer_dispatch'].values()]
        atomic(output_folder / 'reset_first.json', first)
        atomic(output_folder / 'reset_second.json', second)
        atomic(ROOT / 'checks/native.json', dict(passed=True, all_96_configurations=summary,
               stress=stress, request_reset_deterministic=True, native_vllm=True, layers=36,
               matched_prefill_first_token=True, own_sampled_closed_loop=True,
               all_payload_budgets_and_element_histograms_checked=True,
               formal_results=False, validation_output_limit=4,
               scope='Native eager vLLM scheduler/sampler, actual 36-layer plugin calls; diagnostic probes and short validation outputs excluded from quality scores and performance claims',
               code_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'src').glob('*.py'))}))
    finally:
        runner.close()
        lock.close()


if __name__ == '__main__':
    main()
