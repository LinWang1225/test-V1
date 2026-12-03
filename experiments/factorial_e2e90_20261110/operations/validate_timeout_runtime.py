"""GPU smoke check in an isolated request; never writes formal generations."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, gpu_lock, requests, sha
from generate import configuration
from quality_io import run_identity
from timeout_control import RequestTimedOut, generate_with_deadline, read, valid_timeout


def main():
    method = configuration('E0_B1_R2_C2_budget3_S0')
    fingerprint = run_identity(method)
    row = requests()[0]
    lock = gpu_lock()
    runner = None
    try:
        from graph_runner import Runner
        runner = Runner()
        runner.configure(**method, diagnostics=True)
        reference = read(ROOT / 'results/E0_B1_R2_C2_budget3_S0/000000.json')
        result = runner.generate(row, validation_max_tokens=8)
        assert result['generated_ids'] == reference['generated_ids'][:8]
        assert len(result['diagnostics']) == 36
        assert set(result['decode_graph_modes']) == {'FULL'}
        ticks = [0]
        def clock():
            ticks[0] += 1
            return 7201. if ticks[0] >= 16 else 0.
        try:
            generate_with_deadline(runner, runner.generate, row, clock=clock)
        except RequestTimedOut as error:
            record = error.record
            assert valid_timeout(record)
            assert record['generated_tokens'] > 0
            assert record['generated_ids'] == reference['generated_ids'][:record['generated_tokens']]
            assert not runner.engine.has_unfinished_requests()
            assert runner.state.active is False
        else:
            raise AssertionError('Injected clock did not expire')
        output = dict(passed=True, run_fingerprint=fingerprint,
                      native_prefix_match_tokens=8, diagnostics_layers=36, full_decode_graph=True,
                      timeout_clock_injected=True, real_engine_abort=True,
                      partial_output_prefix_match_tokens=record['generated_tokens'],
                      real_engine_has_unfinished_requests=False, formal_results_written=False,
                      timeout_control_sha256=sha(ROOT / 'operations/timeout_control.py'))
        atomic(ROOT / 'operations/timeout_runtime_validation.json', output)
        print(output, flush=True)
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            lock.close()


if __name__ == '__main__':
    main()
