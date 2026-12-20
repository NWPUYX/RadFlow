"""Apply the existing edge bound to accepted unbounded additive observations."""

from math import sqrt

import torch

from .axis_refinement import additive_mask
from .edge_gradient_radflow import EdgeGradientRadFlow, protected_edges
from .weak_additive import dual_coherence


def unbounded_endpoint(pipeline, raw, prior, estimate, anchor):
    dims = (-2, -1)
    outside = ((raw < 0) | (raw > 1)).any(dim=dims, keepdim=True)
    already_clipped = ((raw == 0) | (raw == 1)).float().mean(dim=dims, keepdim=True) >= .005
    valid = ((estimate >= 0) & (estimate <= 1)).all(dim=dims, keepdim=True)
    active = outside & ~already_clipped & valid & (estimate != raw).any(dim=dims, keepdim=True)
    if not active.any():
        return estimate, active
    active = active & additive_mask(pipeline.row.axis.base, raw, prior)
    coherence = (dual_coherence(raw) >= 6 * sqrt(6)).view(-1, 1, 1, 1)
    active = active & coherence
    if not active.any():
        return estimate, active
    _, shifted = protected_edges(raw, estimate.clamp(0, 1), anchor, 1., active)
    return torch.where(active, shifted, estimate), active


class UnboundedEdgeRadFlow(EdgeGradientRadFlow):
    def __init__(self, parent, amount):
        super().__init__(parent)
        self.unbounded_edge_amount = amount

    def correction_with_prior(self, raw, prior):
        estimate, initial, fixed = super().correction_with_prior(raw, prior)
        if self.unbounded_edge_amount == 0 or not ((raw < 0) | (raw > 1)).any():
            return estimate, initial, fixed
        anchor = self.row.axis.base.bias(raw)[0].clamp(0, 1)
        endpoint, active = unbounded_endpoint(self, raw, prior, estimate, anchor)
        restored = torch.where(active, torch.lerp(estimate, endpoint, self.unbounded_edge_amount), estimate)
        return restored, initial, fixed
