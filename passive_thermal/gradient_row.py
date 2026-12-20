"""Expose the selected additive row update through a single inference package."""

import torch
from torch import nn

from .gradient_row_study import gradient_row_update
from .row_refinement import apply_row, baseline
from .unified_radflow import propose


class GradientRowRadFlow(nn.Module):
    def __init__(self, row_pipeline, strength):
        super().__init__()
        self.row = row_pipeline
        self.strength = strength

    @property
    def candidate(self):
        return self.row.axis.base.candidate

    def correction_with_prior(self, raw, prior):
        first, active, fixed = baseline(self.row.axis, raw, prior)
        initial = apply_row(self.row.row_refiner, raw, first, active)
        if not active.any():
            return initial, initial, fixed
        delta = gradient_row_update(raw, initial)
        corrected = torch.where(active, (initial + self.strength * delta).clamp(0, 1), initial)
        return corrected, initial, fixed

    def forward(self, raw, dataset=None):
        base = self.row.axis.base
        with torch.autocast(raw.device.type, enabled=False):
            raw = raw.float()
            prior = propose(raw, base.restorer, base.bias, base.option)
            corrected, _, _ = self.correction_with_prior(raw, prior)
        if dataset is None:
            return corrected
        return corrected, self.candidate.segment(corrected, dataset)
