"""Summarize paired execution-mode timings with equal generated trajectories."""
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import atomic, sha


def main():
    graph = json.loads((ROOT / 'checks/benchmark_graph.json').read_text())
    eager = json.loads((ROOT / 'checks/benchmark_eager.json').read_text())
    assert graph['passed'] and eager['passed'] and len(graph['results']) == len(eager['results']) == 2
    comparisons = []
    for g, e in zip(graph['results'], eager['results']):
        for key in ['case_id', 'input_ids_sha256', 'sampling_seed', 'method', 'generated_ids', 'decode_steps']:
            assert g[key] == e[key], (key, g['case_id'])
        assert g['decode_graph_modes'] == {'FULL': g['decode_steps']}
        assert e['decode_graph_modes'] == {'NONE': e['decode_steps']}
        assert g['decode_steps'] > 0
        comparisons.append(dict(case_id=g['case_id'], input_tokens=g['input_tokens'],
                                decode_steps=g['decode_steps'], generated_ids_identical=True,
                                graph_decode_seconds=g['decode_elapsed_seconds'], eager_decode_seconds=e['decode_elapsed_seconds'],
                                decode_speedup=e['decode_elapsed_seconds'] / g['decode_elapsed_seconds'],
                                graph_capture_cumulative_seconds=g['graph_capture_seconds']))
    total_graph = sum(row['graph_decode_seconds'] for row in comparisons)
    total_eager = sum(row['eager_decode_seconds'] for row in comparisons)
    summary = dict(requests=2, identical_generated_trajectories=True,
                   decode_steps=sum(row['decode_steps'] for row in comparisons),
                   graph_decode_seconds=total_graph, eager_decode_seconds=total_eager,
                   decode_speedup=total_eager / total_graph,
                   graph_decode_time_reduction_fraction=1 - total_graph / total_eager,
                   scope='Two same-code 64-token validation requests, no diagnostic copies/probes; graph setup is separate; not a full-suite runtime forecast or a bit-plane compression performance result')
    atomic(ROOT / 'checks/graph_timing.json', dict(passed=True, summary=summary, comparisons=comparisons,
           benchmark_graph_sha256=sha(ROOT / 'checks/benchmark_graph.json'),
           benchmark_eager_sha256=sha(ROOT / 'checks/benchmark_eager.json')))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
