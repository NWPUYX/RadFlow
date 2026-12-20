"""Extend the validated unbounded edge guard to coherent moderate stripes."""

from math import sqrt

import torch

from .axis_refinement import additive_mask
from .edge_gradient_radflow import protected_edges
from .unbounded_edge_radflow import UnboundedEdgeRadFlow
from .weak_additive import dual_coherence


PREVIOUS_FLOOR = 6 * sqrt(6)


def moderate_endpoint(pipeline, raw, prior, estimate, anchor, floor):
    dims = (-2, -1)
    outside = ((raw < 0) | (raw > 1)).any(dim=dims, keepdim=True)
    clipped = ((raw == 0) | (raw == 1)).float().mean(dim=dims, keepdim=True) >= .005
    bounded = ((estimate >= 0) & (estimate <= 1)).all(dim=dims, keepdim=True)
    active = outside & ~clipped & bounded & (estimate != raw).any(dim=dims, keepdim=True)
    if not active.any():
        return estimate, active, torch.zeros_like(active, dtype=raw.dtype)
    coherence = dual_coherence(raw).view(-1, 1, 1, 1)
    active = active & (coherence >= floor) & (coherence < PREVIOUS_FLOOR)
    if not active.any():
        return estimate, active, coherence
    active = active & additive_mask(pipeline.row.axis.base, raw, prior)
    if not active.any():
        return estimate, active, coherence
    _, shifted = protected_edges(raw, estimate.clamp(0, 1), anchor, 1., active)
    return torch.where(active, shifted, estimate), active, coherence


class UnboundedEdgeCoherenceRadFlow(UnboundedEdgeRadFlow):
    def __init__(self, parent, coherence_floor):
        super().__init__(parent, parent.unbounded_edge_amount)
        self.unbounded_edge_floor_dn = coherence_floor

    def correction_with_prior(self, raw, prior):
        estimate, initial, fixed = super().correction_with_prior(raw, prior)
        if not ((raw < 0) | (raw > 1)).any():
            return estimate, initial, fixed
        anchor = self.row.axis.base.bias(raw)[0].clamp(0, 1)
        endpoint, active, _ = moderate_endpoint(self, raw, prior, estimate, anchor, self.unbounded_edge_floor_dn)
        output = torch.where(active, torch.lerp(estimate, endpoint, self.unbounded_edge_amount), estimate)
        return output, initial, fixed
