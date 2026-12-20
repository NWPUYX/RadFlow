"""Compare a shared semantic residual with equal-capacity domain residuals."""

import torch
from torch import nn
from torch.nn import functional as F


TOTAL_RANK = 96


class ThermalResidual(nn.Module):
    def __init__(self, width, rank, reference):
        super().__init__()
        self.down = nn.Parameter(reference.new_empty((rank, width, 1, 1)))
        self.up = nn.Parameter(reference.new_zeros((width, rank, 1, 1)))

    def forward(self, features):
        return F.conv2d(F.gelu(F.conv2d(features, self.down)), self.up)


class AdaptedSemanticHead(nn.Module):
    def __init__(self, head, adapter):
        super().__init__()
        self.weight = head.weight
        self.bias = head.bias
        self.residual_adapter = adapter

    def forward(self, features):
        return F.conv2d(features + self.residual_adapter(features), self.weight, self.bias)


def attach_semantic_adapters(candidate, scoped, state=None):
    names = sorted(candidate.heads.keys())
    reference = candidate.heads[names[0]].weight
    width = reference.size(1)
    if TOTAL_RANK % len(names):
        raise ValueError("The semantic adapter rank must divide among the domain heads.")
    rank = TOTAL_RANK // len(names) if scoped else TOTAL_RANK
    modules = {key: ThermalResidual(width, rank, reference) for key in (names if scoped else ["shared"])}
    if state is None:
        template = reference.new_empty((TOTAL_RANK, width, 1, 1))
        nn.init.kaiming_uniform_(template, a=5 ** .5)
        with torch.no_grad():
            for residual, initial in zip(modules.values(), template.split(rank), strict=True):
                residual.down.copy_(initial)
    else:
        if set(modules) != set(state):
            raise ValueError("Frozen semantic adapter domains changed.")
        for key, adapter in modules.items():
            saved = state[key]
            if any(not value.isfinite().all() for value in saved.values()):
                raise ValueError(f"Nonfinite values in semantic adapter {key}.")
            adapter.load_state_dict(saved, strict=True)
    for name in names:
        candidate.heads[name] = AdaptedSemanticHead(candidate.heads[name], modules[name if scoped else "shared"])
    return tuple(modules.values())


def remove_adapter_state(candidate, scoped, domains):
    tables = {name: {part: candidate.pop(f"heads.{name}.residual_adapter.{part}") for part in ("down", "up")}
              for name in sorted(domains)}
    if scoped:
        return tables
    first = next(iter(tables.values()))
    if any(not torch.equal(table[key], first[key]) for table in tables.values() for key in first):
        raise ValueError("Shared semantic adapter state diverged between domains.")
    return {"shared": first}
