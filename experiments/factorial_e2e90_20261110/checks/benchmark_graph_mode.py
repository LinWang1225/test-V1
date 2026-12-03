"""Same-code eager/full-graph timing; validation requests, not quality results."""
from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import gpu_lock, requests, atomic
from graph_runner import Runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['eager', 'graph'], required=True)
    args = parser.parse_args()
    lock = gpu_lock()
    rows = requests()
    selected = [max((r for r in rows if r['dataset'] == 'math500'), key=lambda r: r['input_tokens']),
                min((r for r in rows if r['dataset'] not in ('humaneval', 'math500')), key=lambda r: r['input_tokens'])]
    runner = Runner(use_graph=args.mode == 'graph')
    results = []
    try:
        runner.configure('E1_B2_R3', 'C2', diagnostics=False)
        for row in selected:
            runner.generate(row, validation_max_tokens=8, probe_positions=())
            record = runner.generate(row, validation_max_tokens=64, probe_positions=())
            results.append(record)
        atomic(ROOT / 'checks' / f'benchmark_{args.mode}.json', dict(passed=True, mode=args.mode, results=results,
               scope='Two matched actual prompts, 64-token validation ceilings, no raw-KV diagnostic copies or probes; initial graph capture excluded from request elapsed time and separately recorded; no bit-plane or DRAM performance claim'))
    finally:
        runner.close()
        lock.close()


if __name__ == '__main__':
    main()
