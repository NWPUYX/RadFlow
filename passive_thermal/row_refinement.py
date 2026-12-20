"""Isolate the residual row correction at the native readout width."""

import torch
from torch import nn

from .axis_refinement import additive_mask, apply_refinement
from .guard_axis_study import methods as guarded
from .unified_radflow import axis_terms, projection, propose


def baseline(pipeline, raw, prior):
    guard = guarded(pipeline.base, raw, prior)
    active = additive_mask(pipeline.base, raw, prior)
    restored = apply_refinement(pipeline.refiner, raw, guard["guard_050"], active)
    return restored, active, guard["projection"]


def apply_row(refiner, raw, restored, active):
    if not active.any():
        return restored
    _, observed_rows = axis_terms(raw)
    _, restored_rows = axis_terms(restored)
    fixed = projection(raw).transpose(-1, -2)
    delta = refiner.profile(fixed, observed_rows.transpose(-1, -2),
                            restored_rows.transpose(-1, -2), -1).transpose(-1, -2)
    return torch.where(active, (restored + delta).clamp(0, 1), restored)


class RowRefinedRadFlow(nn.Module):
    def __init__(self, axis_pipeline, row_refiner):
        super().__init__()
        self.axis = axis_pipeline
        self.row_refiner = row_refiner

    def forward(self, raw, dataset=None):
        base = self.axis.base
        with torch.autocast(raw.device.type, enabled=False):
            raw = raw.float()
            prior = propose(raw, base.restorer, base.bias, base.option)
            initial, active, _ = baseline(self.axis, raw, prior)
            restored = apply_row(self.row_refiner, raw, initial, active)
        if dataset is None:
            return restored
        return restored, base.candidate.segment(restored, dataset)
