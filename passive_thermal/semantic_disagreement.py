"""Calibrate decisions between two semantic proposals on the same corrected image."""

import torch
from torch import nn


FEATURES = 4
REFERENCE = "anythermal"


def proposals(base, reference):
    base = base.float()
    reference = reference.float()
    incumbent = base.argmax(1)
    challenger = reference.argmax(1)
    own = base.gather(1, incumbent[:, None]).squeeze(1)
    other = reference.gather(1, challenger[:, None]).squeeze(1)
    margins = torch.stack((
        own - base.gather(1, challenger[:, None]).squeeze(1),
        other - reference.gather(1, incumbent[:, None]).squeeze(1),
        own - base.topk(2, dim=1).values[:, 1],
        other - reference.topk(2, dim=1).values[:, 1],
    ), dim=-1)
    return incumbent, challenger, (margins / 4.).tanh()


def scores_from_proposals(logits, incumbent, challenger, features, table, amount):
    if amount == 0.:
        return logits
    log_odds = (features * table["weight"]).sum(dim=-1) + table["bias"][incumbent, challenger]
    accepted = ((incumbent != challenger) & table["supported"][incumbent, challenger]
                & (log_odds > 2. * (1. - amount)))
    channel = challenger[:, None]
    original = logits.float().gather(1, channel)
    proposed = logits.float().amax(dim=1, keepdim=True) + 1.
    return logits.float().scatter(1, channel, torch.where(accepted[:, None], proposed, original))


class SemanticDisagreementRadFlow(nn.Module):
    def __init__(self, base, experts, tables, amount):
        super().__init__()
        self.base = base
        self.experts = nn.ModuleDict(experts)
        self.tables = nn.ModuleDict({name: nn.ParameterDict({
            key: nn.Parameter(value, requires_grad=False) for key, value in table.items()})
            for name, table in tables.items()})
        self.amount = amount

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0.:
            return self.base(raw, dataset)
        corrected, original = self.base(raw, dataset)
        incumbent, challenger, features = proposals(original, self.experts[dataset](corrected))
        return corrected, scores_from_proposals(original, incumbent, challenger, features, self.tables[dataset], self.amount)
