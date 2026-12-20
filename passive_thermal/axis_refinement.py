"""Bounded zero-mean updates to the observed row and column subspace."""

import torch
from torch import nn
from torch.nn import functional as F

from .guard_axis_study import methods as guarded
from .unified_radflow import axis_terms, curvature, projection, propose


GUARD_SOURCES = (
    "guard_axis_study.py", "blend_axis_study.py", "unified_risk_study.py", "axis_frequency.py",
)


class AxisResidualRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        width = 24
        self.input = nn.Conv1d(19, width, 1)
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2 * d, dilation=d)
                                    for d in (1, 3, 9, 27))
        self.output = nn.Conv1d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def profile(self, fixed, measured, inferred, orientation):
        measured, inferred = measured.squeeze(-2), inferred.squeeze(-2)
        residual = measured - inferred
        level = fixed.mean(dim=(-2, -1), keepdim=False).unsqueeze(-1) - .5
        roughness = curvature(residual).abs().median(dim=-1, keepdim=True).values
        features = [measured, inferred, residual, curvature(residual), level.expand_as(measured),
                    roughness.expand_as(measured), torch.full_like(measured, orientation / 16)]
        for band in fixed.chunk(4, dim=-2):
            local = band.mean(dim=-2)
            gradient = F.pad(local.diff(dim=-1).abs(), (1, 0))
            spread = band.var(dim=-2, unbiased=False).clamp_min(1e-8).sqrt()
            features.extend((local - .5, gradient, spread))
        value = F.gelu(self.input(torch.cat(features, dim=1) * 16))
        for layer in self.layers:
            value = value + .5 * F.gelu(layer(value))
        update = .02 * self.output(value).tanh()
        return (update - update.mean(dim=-1, keepdim=True)).unsqueeze(-2)

    def forward(self, raw, base):
        fixed = projection(raw)
        raw_col, raw_row = axis_terms(raw)
        base_col, base_row = axis_terms(base)
        columns = self.profile(fixed, raw_col, base_col, 1)
        rows = self.profile(fixed.transpose(-1, -2), raw_row.transpose(-1, -2), base_row.transpose(-1, -2), -1)
        return columns, rows.transpose(-1, -2)


def additive_mask(pipeline, raw, prior):
    probabilities = pipeline.candidate.classify(raw, prior).softmax(dim=1)
    supported = (probabilities[:, 1:].sum(dim=1) > pipeline.candidate.threshold)
    return (supported & (probabilities[:, 1] >= probabilities[:, 2])).view(-1, 1, 1, 1)


def apply_refinement(refiner, raw, base, active):
    if not active.any():
        return base
    col, row = refiner(raw, base)
    corrected = (base + col + row).clamp(0, 1)
    return torch.where(active, corrected, base)


class RefinedRadFlow(nn.Module):
    """Apply the same bounded restoration before either shared segmentation readout."""

    def __init__(self, base, refiner):
        super().__init__()
        self.base = base
        self.refiner = refiner

    def forward(self, raw, dataset=None):
        with torch.autocast(raw.device.type, enabled=False):
            raw = raw.float()
            prior = propose(raw, self.base.restorer, self.base.bias, self.base.option)
            proposal = guarded(self.base, raw, prior)["guard_050"]
            corrected = apply_refinement(self.refiner, raw, proposal, additive_mask(self.base, raw, prior))
        if dataset is None:
            return corrected
        return corrected, self.base.candidate.segment(corrected, dataset)
