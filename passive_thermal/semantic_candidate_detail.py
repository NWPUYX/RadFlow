"""Use an aligned low-pass thermal view to calibrate existing class proposals."""

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_candidate_expansion import expansion_inputs
from .semantic_candidate_outcomes import outcome_logits
from .semantic_candidate_risk import SemanticCandidateRiskRadFlow, select_risk_bounded


def detail_response(corrected, teacher, incumbent, candidates, features):
    size = corrected.shape[-2:]
    smaller = tuple(max(1, round(length * .75)) for length in size)
    reduced = F.interpolate(corrected.float(), size=smaller, mode="bilinear", align_corners=False, antialias=True)
    scores = teacher(reduced).float()
    scores = F.interpolate(scores, size=size, mode="bilinear", align_corners=False)
    margin = scores.gather(1, candidates) - scores.gather(1, incumbent[:, None])
    return ((margin / 4.).tanh() - features[..., 1]) * .5


def detail_inputs(pipe, raw, domain):
    corrected, primary, incumbent, candidates, shared, features = expansion_inputs(pipe, raw, domain)
    signal = detail_response(corrected, pipe.experts[domain], incumbent, candidates, features)
    return corrected, primary, incumbent, candidates, shared, features, signal


def select_detail(primary, incumbent, candidates, shared, features, signal, table, amount, limit, weights, level):
    if not amount or not level:
        return select_risk_bounded(primary, incumbent, candidates, shared, features, table, amount, limit)
    logits = outcome_logits(features, incumbent[:, None], candidates, table["weight"], table["bias"])
    probability = (logits + level * signal.unsqueeze(-1) * weights).softmax(dim=-1)
    utility = (probability * table["utility"][incumbent[:, None], candidates]).sum(dim=-1)
    allowed = shared & table["supported"][incumbent[:, None], candidates] & (probability[..., 1] - probability[..., 0] <= limit)
    gain, position = utility.masked_fill(~allowed, -torch.inf).max(1, keepdim=True)
    chosen = candidates.gather(1, position)
    original = primary.float().gather(1, chosen)
    proposal = torch.where(gain > (1. - amount) / 4., primary.float().amax(1, keepdim=True) + 1., original)
    return primary.float().scatter(1, chosen, proposal)


class SemanticCandidateDetailRadFlow(SemanticCandidateRiskRadFlow):
    def __init__(self, base, tables, amounts, limits, calibration):
        super().__init__(base, tables, amounts, limits)
        self.levels = calibration["levels"]
        self.weights = nn.ParameterDict({key: nn.Parameter(value, requires_grad=False)
                                         for key, value in calibration["weights"].items()})

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset] or not self.amounts[dataset]:
            return super().forward(raw, dataset)
        corrected, primary, *evidence = detail_inputs(self.base, raw, dataset)
        result = select_detail(primary, *evidence, self.tables[dataset], self.amounts[dataset], self.limits[dataset],
                               self.weights[dataset], self.levels[dataset])
        return corrected, result
