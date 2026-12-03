"""Integer prerequisite-aware convex-envelope greedy, not a general optimum.

Each unit starts at zero. Positive multi-bit jumps can cross a negative
intermediate marginal. A residual pass admits affordable positive refinements.
Ties use unit order, then shallowest target. Raw empirical curves are preserved.
"""
import torch


def allocate(risk, cost, budget):
    if risk.shape[-1] != 5:
        raise ValueError('Five depths required')
    shape = risk.shape[:-1]
    d = risk.reshape(-1, 5)
    costs = torch.broadcast_to(cost, shape).reshape(-1).long()
    limit = torch.as_tensor(budget, device=d.device, dtype=torch.int64).clamp_min(0)
    levels = torch.arange(5, device=d.device)
    current = torch.zeros(len(d), device=d.device, dtype=torch.int64)
    slopes, edgecost, destinations = [], [], []
    for _ in range(4):
        delta = levels[None] - current[:, None]
        gain = d.gather(1, current[:, None]) - d
        ratio = gain / (delta.clamp_min(1) * costs[:, None].clamp_min(1))
        ratio = torch.where((delta > 0) & (costs[:, None] > 0), ratio, -float('inf'))
        target = ratio.argmax(-1)
        priority = ratio.gather(1, target[:, None]).squeeze(1)
        valid = priority > 0
        jump = torch.where(valid, target - current, 0)
        slopes.append(torch.where(valid, priority, -float('inf')))
        edgecost.append(jump * costs)
        destinations.append(torch.where(valid, target, current))
        current = torch.where(valid, target, current)
    priority = torch.stack(slopes, -1).cummin(-1).values
    edges = torch.stack(edgecost, -1)
    ends = torch.stack(destinations, -1)
    order = torch.argsort(priority.flatten(), descending=True, stable=True)
    selected = (edges.flatten()[order].cumsum(0) <= limit) & (priority.flatten()[order] > 0)
    target = torch.where(selected, ends.flatten()[order], 0)
    depth = torch.zeros(len(d), device=d.device, dtype=torch.int64)
    depth.scatter_reduce_(0, order // 4, target, reduce='amax', include_self=True)
    remaining = (limit - (depth * costs).sum()).clamp_min(0)
    delta = levels[None] - depth[:, None]
    extra = delta * costs[:, None]
    gain = d.gather(1, depth[:, None]) - d
    valid = (delta > 0) & (extra <= remaining) & (gain > 0) & (costs[:, None] > 0)
    ratio = torch.where(valid, gain / extra.clamp_min(1), -float('inf'))
    # Largest affordable gain per unit, then benefit/cost ordering across units.
    target = torch.where(valid, gain, -float('inf')).argmax(-1)
    priority = ratio.gather(1, target[:, None]).squeeze(1)
    extra = extra.gather(1, target[:, None]).squeeze(1).clamp_min(0)
    order = torch.argsort(priority, descending=True, stable=True)
    selected = (extra[order].cumsum(0) <= remaining) & (priority[order] > 0)
    depth[order] = torch.where(selected, target[order], depth[order])
    return depth.reshape(shape).to(torch.uint8)


def histogram(depth, cost):
    weights = torch.broadcast_to(cost, depth.shape).reshape(-1).long()
    output = torch.zeros(5, device=depth.device, dtype=torch.int64)
    output.scatter_add_(0, depth.reshape(-1).long(), weights)
    return output


def from_gains(gain):
    # D4 is a unit-specific constant and unnecessary for fixed-budget ranking.
    return torch.cat((gain.flip(-1).cumsum(-1).flip(-1), torch.zeros_like(gain[..., :1])), -1)


def curve_representation(curve, representation):
    if representation == 'S0':
        return curve
    gain = curve[..., :-1] - curve[..., 1:]
    if representation == 'S2':
        gain = gain.half().float()
    elif representation != 'S1':
        raise ValueError(representation)
    if not torch.isfinite(gain).all():
        raise ValueError('Curve gain overflow; scaled format needed')
    return from_gains(gain)
