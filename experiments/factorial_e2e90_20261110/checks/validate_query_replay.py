"""Changing the device Query must change allocation on an existing graph."""
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import gpu_lock, atomic, sha
from assets import load_assets
from graph_layer import Layer


def main():
    lock = gpu_lock()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    checks = []
    for identity, controller in [('E0_B0_R0', 'C0'), ('E1_B2_R3', 'C2')]:
        active = torch.zeros((), device='cuda', dtype=torch.int64)
        core = Layer(load_assets(identity, 0, controller), int(identity[-1]), controller,
                     capacity=256, workcap=256, active=active)
        k, v = torch.randn(8, 129, 128, device='cuda'), torch.randn(8, 129, 128, device='cuda')
        q = torch.zeros(8, 4, 128, device='cuda')
        n = torch.tensor(129, device='cuda', dtype=torch.int32)
        core.initialize(k[:, :128], v[:, :128])
        for _ in range(3):
            core.step(q, k[:, 128:], v[:, 128:], n)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = core.step(q, k[:, 128:], v[:, 128:], n)
        active.fill_(1)
        graph.replay()
        torch.cuda.synchronize()
        zero_depth = core.depths[0].clone()
        zero_output = output.clone()
        assert not zero_depth.any()
        q.copy_(torch.randn_like(q))
        graph.replay()
        torch.cuda.synchronize()
        assert core.depths[0].any() and not torch.equal(output, zero_output)
        core.sync_host()
        assert core.calls == 2
        checks.append(dict(identity=identity, controller=controller,
                           zero_query_K_payload_zero=True, changed_query_changes_allocation_and_output=True,
                           no_recapture_between_queries=True))
    atomic(ROOT / 'checks/query_replay.json', dict(passed=True, checks=checks,
           graph_layer_sha256=sha(ROOT / 'src/graph_layer.py')))
    lock.close()
    print('Dynamic Query allocation changed on the same captured graphs')


if __name__ == '__main__':
    main()
