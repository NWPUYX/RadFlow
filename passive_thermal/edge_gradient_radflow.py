"""Protect vertical edges with feasible common intensity translations."""

import torch
from torch.nn import functional as F

from .censored_recovery import axis_fit
from .edge_projection_radflow import TOLERANCE
from .gain_eval import reference_masks
from .joint_axis_dose_radflow import JointAxisDoseRadFlow
from .long_column_radflow import long_column_active
from .semantic_context_radflow import SemanticContextRadFlow


def group_shifts(links, lower, upper):
    """Find the closest feasible shared shift per contiguous horizontal edge run."""
    index = F.pad((~links).long().cumsum(dim=-1), (1, 0))
    lo = torch.full_like(lower, -torch.inf).scatter_reduce_(-1, index, lower, reduce="amax", include_self=True)
    hi = torch.full_like(upper, torch.inf).scatter_reduce_(-1, index, upper, reduce="amin", include_self=True)
    lo = lo.gather(-1, index)
    hi = hi.gather(-1, index)
    linked = F.pad(links, (1, 0)) | F.pad(links, (0, 1))
    accepted = linked & (lo <= hi)
    return torch.zeros_like(lo).maximum(lo).minimum(hi), accepted


def protected_edges(raw, estimate, anchor, amount, active):
    offset, supported = axis_fit(raw, estimate)
    floor = torch.where(supported & (raw == 1), estimate.minimum(1 - offset), 0.)
    ceiling = torch.where(supported & (raw == 0), estimate.maximum(-offset), 1.)
    lower = floor.clamp_min(0).maximum(anchor - TOLERANCE)
    upper = ceiling.clamp_max(1).minimum(anchor + TOLERANCE)
    mask = reference_masks(estimate)
    reference = reference_masks(anchor)
    endpoint = estimate.maximum(lower).minimum(upper)
    eligible = active & (lower <= upper) & mask["vertical_edge"] & reference["vertical_edge"]
    elementwise = torch.where(eligible, torch.lerp(estimate, endpoint, amount), estimate)
    pair = mask["vertical_edge_pairs"] & reference["vertical_edge_pairs"]
    pair = pair & eligible[..., :-1] & eligible[..., 1:]
    shift, accepted = group_shifts(pair, lower - estimate, upper - estimate)
    grouped = torch.where(accepted, estimate + amount * shift, elementwise)
    return elementwise, grouped


class EdgeGradientRadFlow(SemanticContextRadFlow):
    def __init__(self, parent):
        super().__init__(parent, parent.context_amount)

    def correction_with_prior(self, raw, prior):
        estimate, initial, fixed = JointAxisDoseRadFlow.correction_with_prior(self, raw, prior)
        active = long_column_active(self, raw, prior, estimate)
        if not active.any():
            return estimate, initial, fixed
        anchor = self.row.axis.base.bias(raw)[0].clamp(0, 1)
        _, grouped = protected_edges(raw, estimate, anchor, self.edge_amount, active)
        return grouped, initial, fixed
