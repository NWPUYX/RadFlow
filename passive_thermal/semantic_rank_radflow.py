"""Bounded class ranking over existing native and tiled semantic evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_context_radflow import tiled_logits


FEATURES = 4


def context_views(base, raw, dataset):
    corrected = base(raw)
    tiled = tiled_logits(base.candidate, corrected, dataset)
    native = base.candidate.segment(corrected, dataset)
    return corrected, torch.lerp(native, tiled, base.context_amount), native, tiled


def box_probability(probability, width):
    span = width // 2
    horizontal = F.avg_pool2d(probability, (1, width), stride=1, padding=(0, span), count_include_pad=False)
    return F.avg_pool2d(horizontal, (width, 1), stride=1, padding=(span, 0), count_include_pad=False)


def rank_features(fused, native, tiled):
    fused = fused.float()
    ids = fused.argsort(dim=1, descending=True, stable=True)[:, :3]
    scores = fused.gather(1, ids)
    contrast = (native.float() - tiled.float()).gather(1, ids)
    contrast = contrast - contrast[:, :1]
    probability = fused.softmax(dim=1)
    local = [box_probability(probability, width).gather(1, ids).clamp_min(1e-8).log() for width in (9, 25)]
    neighborhood = [evidence - evidence[:, :1] - (scores - scores[:, :1]) for evidence in local]
    features = torch.stack((contrast, contrast.abs(), *neighborhood), dim=-1).clamp(-6., 6.)
    return ids, scores, features


def boost(weight, ids, features, candidate_dim):
    bounded = ((weight[ids] * features).sum(dim=-1)).sigmoid()
    return bounded - bounded.amin(dim=candidate_dim, keepdim=True)


def rerank(fused, ids, scores, features, weight, amount):
    if amount == 0:
        return fused
    updated = scores + amount * boost(weight, ids, features, 1)
    return fused.float().scatter(1, ids, updated)


class SemanticRankRadFlow(nn.Module):
    def __init__(self, base, tables, amount):
        super().__init__()
        self.base = base
        self.amount = amount
        self.tables = nn.ParameterDict({name: nn.Parameter(value, requires_grad=False) for name, value in tables.items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0:
            return self.base(raw, dataset)
        corrected, fused, native, tiled = context_views(self.base, raw, dataset)
        ids, scores, features = rank_features(fused, native, tiled)
        return corrected, rerank(fused, ids, scores, features, self.tables[dataset], self.amount)
