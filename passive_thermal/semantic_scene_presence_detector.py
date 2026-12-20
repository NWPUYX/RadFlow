"""Estimate which labels a scene contains before suppressing unsupported predictions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_cross_expert_evidence import pair_evidence, select_with_response


DOMAIN = "soda"
FEATURES = 12


def spatial_evidence(logits):
    scores = logits.float()
    top = scores.topk(2, dim=1)
    classes = torch.arange(scores.size(1), device=scores.device)[None, :, None, None]
    second = torch.where(classes == top.indices[:, :1], top.values[:, 1:2], top.values[:, :1])
    margin = ((scores - second) / 4.).tanh()
    local = F.avg_pool2d(margin, 7, stride=4, padding=3, count_include_pad=False).flatten(2)
    tail = local.topk(max(1, math.ceil(local.size(-1) * .01)), dim=-1).values.mean(-1)
    return torch.stack((margin.amax(dim=(-2, -1)), local.amax(-1), tail, margin.clamp_min(0.).mean((-2, -1))), dim=-1)


def presence_inputs(control, raw):
    pipe = control.control.control
    corrected, primary = pipe.base(raw, DOMAIN)
    unip = pipe.references[DOMAIN](corrected)
    anythermal = pipe.base.base.experts[DOMAIN](corrected)
    fields = pair_evidence(primary, unip, anythermal)
    logits = select_with_response(primary, *fields, pipe.tables[DOMAIN], pipe.levels[DOMAIN], pipe.base.limits[DOMAIN],
                                  control.weights[DOMAIN], control.strengths[DOMAIN])
    evidence = torch.cat([spatial_evidence(scores) for scores in (primary, unip, anythermal)], dim=-1)
    return corrected, logits, evidence


def presence_scores(evidence, head):
    return ((evidence - head["mean"]) / head["scale"] * head["weight"]).sum(-1) + head["bias"]


def apply_detector(logits, presence, thresholds, active, strength):
    if not strength:
        return logits
    remove = active & (presence < thresholds - 2. * (1. - strength))
    remove &= ~remove.all(dim=1, keepdim=True)
    scores = logits.float()
    return torch.where(remove[..., None, None], scores.amin(dim=1, keepdim=True) - 1., scores)


class SemanticScenePresenceRadFlow(nn.Module):
    def __init__(self, base, calibration):
        super().__init__()
        self.base = base
        self.strength = calibration["strength"]
        self.head = nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in calibration["head"].items()})
        self.register_buffer("thresholds", calibration["thresholds"])
        self.register_buffer("active", calibration["active"])

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset != DOMAIN or not self.strength:
            return self.base(raw, dataset)
        corrected, logits, evidence = presence_inputs(self.base, raw)
        return corrected, apply_detector(logits, presence_scores(evidence, self.head), self.thresholds, self.active, self.strength)
