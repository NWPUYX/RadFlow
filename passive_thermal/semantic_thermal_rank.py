"""Use stripe-invariant thermal texture to qualify existing semantic evidence."""

import torch
from torch.nn import functional as F

from .semantic_rank_radflow import FEATURES, SemanticRankRadFlow, box_probability, context_views, rank_features, rerank


THERMAL_FEATURES = FEATURES + 2


def mixed_difference(raw, offset):
    """The row and column first differences commute and cancel additive stripe offsets."""
    width = raw.float().diff(dim=-1) if offset == 1 else raw[..., offset:].float() - raw[..., :-offset].float()
    delta = width[..., offset:, :] - width[..., :-offset, :]
    before = offset // 2
    after = offset - before
    return F.pad(delta, (before, after, before, after), mode="replicate")


def texture_cue(raw, offset, window):
    magnitude = box_probability(mixed_difference(raw, offset).abs(), window)
    return magnitude / (magnitude + 1. / 255.)


def thermal_rank_features(fused, native, tiled, raw):
    ids, scores, features = rank_features(fused, native, tiled)
    fine = features[..., 2] * texture_cue(raw, 1, 9)
    coarse = features[..., 3] * texture_cue(raw, 3, 25)
    extended = torch.cat((features, fine.unsqueeze(-1), coarse.unsqueeze(-1)), dim=-1)
    return ids, scores, extended


class SemanticThermalRankRadFlow(SemanticRankRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0.:
            return self.base(raw, dataset)
        corrected, fused, native, tiled = context_views(self.base, raw, dataset)
        ids, scores, features = thermal_rank_features(fused, native, tiled, raw)
        return corrected, rerank(fused, ids, scores, features, self.tables[dataset], self.amount)
