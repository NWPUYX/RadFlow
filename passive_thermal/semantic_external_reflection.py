"""Calibrate the frozen external proposal using its aligned flip response."""

import torch
from torch import nn

from .semantic_candidate_outcomes import outcome_logits
from .semantic_candidate_risk import select_risk_bounded
from .semantic_external_proposals import proposal_fields


def reflected_proposal(baseline, ordinary, reflected):
    incumbent, alternative, eligible, features = proposal_fields(baseline, ordinary)
    score = reflected.float()
    margin = score.gather(1, alternative) - score.gather(1, incumbent[:, None])
    response = ((margin / 4.).tanh() - features[..., 1]) * .5
    return incumbent, alternative, eligible, features, response


def reflection_inputs(control, raw, name):
    corrected, baseline = control.base(raw, name)
    expert = control.references[name]
    normal = expert(corrected)
    reversed_scores = expert(corrected.flip(-1)).flip(-1)
    return corrected, baseline, *reflected_proposal(baseline, normal, reversed_scores)


def select_reflection(baseline, incumbent, alternative, eligible, evidence, response, table, amount, limit, weights, level):
    if not amount or not level:
        return select_risk_bounded(baseline, incumbent, alternative, eligible, evidence, table, amount, limit)
    logits = outcome_logits(evidence, incumbent[:, None], alternative, table["weight"], table["bias"])
    probability = (logits + level * response[..., None] * weights).softmax(-1)
    gain = (probability * table["utility"][incumbent[:, None], alternative]).sum(-1)
    allowed = eligible & table["supported"][incumbent[:, None], alternative]
    changed = allowed & (gain > (1. - amount) / 4.) & (probability[..., 1] - probability[..., 0] <= limit)
    original = baseline.float().gather(1, alternative)
    result = torch.where(changed, baseline.float().amax(1, keepdim=True) + 1., original)
    return baseline.float().scatter(1, alternative, result)


class SemanticExternalReflectionRadFlow(nn.Module):
    def __init__(self, base, calibration):
        super().__init__()
        self.base = base
        self.levels = calibration["levels"]
        self.weights = nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in calibration["weights"].items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, baseline, *fields = reflection_inputs(self.base, raw, dataset)
        result = select_reflection(baseline, *fields, self.base.tables[dataset], self.base.levels[dataset],
                                   self.base.base.limits[dataset], self.weights[dataset], self.levels[dataset])
        return corrected, result
