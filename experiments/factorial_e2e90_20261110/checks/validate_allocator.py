"""Exhaustive small knapsacks quantify heuristic gaps and check invariants."""
from pathlib import Path
import itertools
import json
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from allocation import allocate, curve_representation
from common import atomic, sha


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261110)
    checks, max_gap = [], 0.
    for case in range(45):
        costs = torch.randint(1, 4, (4,))
        if case < 15:
            gains = torch.sort(torch.rand(4, 4), descending=True).values
            d = torch.cat((gains.flip(-1).cumsum(-1).flip(-1), torch.zeros(4, 1)), -1)
            costs.fill_(1)
        else:
            d = torch.rand(4, 5) * 10
        candidates = torch.tensor(list(itertools.product(range(5), repeat=4)))
        candidate_costs = (candidates * costs).sum(-1)
        candidate_risks = d[torch.arange(4)[None], candidates].sum(-1)
        for budget in range(4 * int(costs.sum()) + 1):
            depth = allocate(d, costs, budget).long()
            spent = int((depth * costs).sum())
            actual = float(d[torch.arange(4), depth].sum())
            optimum = float(candidate_risks[candidate_costs <= budget].min())
            gap = max(0., actual - optimum)
            assert spent <= budget and ((depth >= 0) & (depth <= 4)).all()
            assert actual <= float(d[:, 0].sum()) + 1e-5
            assert torch.all(d[torch.arange(4), depth] <= d[:, 0] + 1e-5)
            if case < 15:
                assert gap < 1e-5, (case, budget, gap)
            max_gap = max(max_gap, gap)
            checks.append(dict(case=case, budget=budget, spent=spent, optimal_risk=optimum, allocated_risk=actual, gap=gap))
    for d, expected in [(torch.tensor([[3., 4., 1., 2., 0.]]), 2),
                        (torch.tensor([[1., 2., 3., 4., 5.]]), 0)]:
        result = int(allocate(d, torch.tensor(1), 2)[0])
        assert result == expected
    assert not allocate(torch.rand(4, 5), torch.zeros(4), 5).any()
    random_curves = torch.rand(500, 5)
    representation = {}
    original = allocate(random_curves, torch.tensor(1), 1250)
    for mode in ('S1', 'S2'):
        transformed = curve_representation(random_curves, mode)
        changed = allocate(transformed, torch.tensor(1), 1250)
        representation[mode] = dict(changed_unit_count=int((original != changed).sum()),
                                    max_offset_removed_curve_error=float((transformed - (random_curves - random_curves[:, -1:])).abs().max()))
    atomic(ROOT / 'checks/allocator.json', dict(passed=True, count=len(checks),
           convex_equal_cost_exact=True, arbitrary_case_max_gap=max_gap,
           claim='Prerequisite-aware heuristic; arbitrary nonconvex or unequal-cost cases are not claimed optimal',
           representation=representation, cases=checks,
           code_sha256=sha(ROOT / 'src/allocation.py')))
    print(json.dumps(dict(passed=True, cases=len(checks), max_gap=max_gap, representation=representation)))


if __name__ == '__main__':
    main()
