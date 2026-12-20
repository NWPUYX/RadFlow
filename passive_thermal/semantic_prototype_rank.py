"""Use frozen thermal embedding prototypes as bounded evidence for existing candidates."""

import torch
from torch import nn
from torch.nn import functional as F

from .native_thermal_alignment import native_student_features
from .semantic_context_radflow import tiled_logits
from .semantic_rank_radflow import boost, rank_features


def prototype_views(ranker, raw, dataset):
    base = ranker.base
    corrected = base(raw)
    tiled = tiled_logits(base.candidate, corrected, dataset)
    native, dense = native_student_features(base.candidate, corrected, dataset)
    return corrected, torch.lerp(native, tiled, base.context_amount), native, tiled, dense


def prototype_delta(dense, centers, ids, supported, previous):
    normed = F.normalize(dense.float(), dim=1, eps=1e-6)
    cosine = F.conv2d(normed, centers[:, :, None, None])
    cosine = F.interpolate(cosine, size=ids.shape[-2:], mode="bilinear", align_corners=False).gather(1, ids)
    strength = (12. * (cosine - cosine[:, :1])).sigmoid()
    relative = strength - strength.amin(dim=1, keepdim=True)
    return torch.where(supported[ids].all(dim=1, keepdim=True), relative, previous)


def blend_scores(fused, ids, scores, previous, candidate, rank_amount, amount):
    correction = previous if amount == 0. else torch.lerp(previous, candidate, amount)
    return fused.float().scatter(1, ids, scores + rank_amount * correction)


class SemanticPrototypeRankRadFlow(nn.Module):
    def __init__(self, ranker, tables, amount):
        super().__init__()
        self.base = ranker
        self.amount = amount
        self.centers = nn.ParameterDict({name: nn.Parameter(row["centers"], requires_grad=False)
                                         for name, row in tables.items()})
        self.supported = nn.ParameterDict({name: nn.Parameter(row["supported"], requires_grad=False)
                                           for name, row in tables.items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0.:
            return self.base(raw, dataset)
        corrected, fused, native, tiled, dense = prototype_views(self.base, raw, dataset)
        ids, scores, features = rank_features(fused, native, tiled)
        previous = boost(self.base.tables[dataset], ids, features, 1)
        proposal = prototype_delta(dense, self.centers[dataset], ids, self.supported[dataset], previous)
        return corrected, blend_scores(fused, ids, scores, previous, proposal, self.base.amount, self.amount)
