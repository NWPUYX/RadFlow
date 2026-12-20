"""Veto semantic labels only when both frozen models provide weak image evidence."""

import torch
from torch import nn

from .semantic_candidate_risk import select_risk_bounded
from .semantic_external_proposals import proposal_fields


def label_support(scores):
    batch, classes = scores.shape[:2]
    top = scores.float().flatten(2).topk(2, dim=1)
    certainty = (top.values[:, 0] - top.values[:, 1]).clamp(0., 4.) / 4.
    counts = certainty.new_zeros((batch, classes)).scatter_add_(1, top.indices[:, 0], certainty)
    return counts / certainty.shape[-1]


def presence_inputs(control, raw, domain):
    corrected, base = control.base(raw, domain)
    scores = control.references[domain](corrected)
    proposals = proposal_fields(base, scores)
    prediction = select_risk_bounded(base, *proposals, control.tables[domain], control.levels[domain],
                                     control.base.limits[domain])
    support = torch.maximum(label_support(base), label_support(scores))
    return corrected, prediction, support


def calibrate_presence(scores, labels, alpha):
    levels = scores.new_zeros(scores.shape[-1])
    for label in range(scores.shape[-1]):
        values = scores[labels[:, label], label]
        position = int((len(values) + 1) * alpha)
        if 0 < position <= len(values):
            levels[label] = values.kthvalue(position).values
    return levels


def apply_presence(scores, support, thresholds, level):
    if not level:
        return scores
    suppress = support < thresholds * level
    suppress.scatter_(1, support.argmax(1, keepdim=True), False)
    winner = scores.argmax(1).flatten(1)
    denied = suppress.gather(1, winner).reshape(scores.shape[0], 1, *scores.shape[-2:])
    return scores.masked_fill(denied & suppress[:, :, None, None], -torch.inf)


class SemanticPresenceSupportRadFlow(nn.Module):
    def __init__(self, base, calibration):
        super().__init__()
        self.base = base
        self.levels = calibration["levels"]
        self.thresholds = nn.ParameterDict({key: nn.Parameter(v, requires_grad=False)
                                            for key, v in calibration["thresholds"].items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, scores, support = presence_inputs(self.base, raw, dataset)
        return corrected, apply_presence(scores, support, self.thresholds[dataset], self.levels[dataset])
