"""Predict only a bounded smooth column error from a fixed corrected frame."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_column_radflow import AdaptiveColumnRadFlow
from .axis_frequency import lowpass
from .axis_refinement import additive_mask
from .censored_recovery import axis_fit
from .unified_radflow import axis_terms, projection
from .weak_additive import dual_coherence


SIGMA = 6
MAX_DN = 1.5


class LongColumnRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        width = 32
        self.input = nn.Conv1d(27, width, 1)
        self.context = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation)
                                     for dilation in (1, 2, 4, 8, 16))
        self.output = nn.Conv1d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, raw, restored):
        margin = .5 / 255
        visible = (raw > margin) & (raw < 1 - margin)
        invariant = projection(raw)
        raw_col, _ = axis_terms(raw)
        restored_col, _ = axis_terms(restored)
        features = [raw_col, restored_col, lowpass(raw_col - restored_col, SIGMA)]
        for obs, corr, guide, valid in zip(*(value.tensor_split(4, dim=-2)
                                              for value in (raw, restored, invariant, visible)), strict=True):
            count = valid.sum(-2, keepdim=True).clamp_min(1)
            mean = (guide * valid).sum(-2, keepdim=True) / count
            spread = (((guide - mean).square() * valid).sum(-2, keepdim=True) / count).clamp_min(1e-8).sqrt()
            use = valid[..., 1:, :] & valid[..., :-1, :]
            variation = (guide.diff(dim=-2).abs() * use).sum(-2, keepdim=True) / use.sum(-2, keepdim=True).clamp_min(1)
            features.extend(((obs * valid).sum(-2, keepdim=True) / count - .5,
                             ((obs - corr) * valid).sum(-2, keepdim=True) / count, mean - .5,
                             spread, variation, valid.float().mean(-2, keepdim=True) - .5))
        value = F.gelu(self.input(torch.cat(features, dim=1).squeeze(-2) * 8))
        for layer in self.context:
            value = value + .5 * F.gelu(layer(value))
        update = lowpass(self.output(value).unsqueeze(-2), SIGMA)
        limit = MAX_DN / 255
        return update * (limit / (limit + update.abs().amax(-1, keepdim=True)))


def long_column_active(pipeline, raw, prior, baseline):
    route = additive_mask(pipeline.row.axis.base, raw, prior)
    clipped = ((raw == 0) | (raw == 1)).float().mean(dim=(-2, -1), keepdim=True)
    allowed = route & (clipped >= .005) & (baseline != raw).any(dim=(-2, -1), keepdim=True)
    if allowed.any():
        allowed = allowed & (dual_coherence(raw) >= 6 * math.sqrt(6)).view(-1, 1, 1, 1)
    return allowed


def apply_long_column(refiner, raw, baseline, active):
    if not active.any():
        return baseline
    delta = refiner(raw, baseline)
    candidate = (baseline + delta).clamp(0, 1)
    offset, supported = axis_fit(raw, baseline)
    old = baseline + offset
    proposed = candidate + offset - delta
    tolerance = 1e-7
    disagrees = (((raw == 0) & (proposed.relu() > old.relu() + tolerance)) |
                 ((raw == 1) & ((1 - proposed).relu() > (1 - old).relu() + tolerance)))
    return torch.where(active & ~(supported & disagrees), candidate, baseline)


class LongColumnRadFlow(AdaptiveColumnRadFlow):
    def __init__(self, row_pipeline, strength, evidence_threshold, weak_threshold, refiner):
        super().__init__(row_pipeline, strength, evidence_threshold, weak_threshold)
        self.long_column = refiner

    def correction_with_prior(self, raw, prior):
        baseline, initial, fixed = super().correction_with_prior(raw, prior)
        active = long_column_active(self, raw, prior, baseline)
        return apply_long_column(self.long_column, raw, baseline, active), initial, fixed
