"""Use the minimum calibrated movement toward a feasible local risk bound."""

import torch

from .censored_recovery import axis_fit
from .gain_eval import reference_masks
from .joint_axis_dose_radflow import JointAxisDoseRadFlow
from .long_column_radflow import long_column_active


TOLERANCE = 1.999 / 255


def projection(raw, estimate, anchor):
    """Project onto the reference ball intersected with non-worsening censor bounds."""
    offset, supported = axis_fit(raw, estimate)
    floor = torch.where(supported & (raw == 1), estimate.minimum(1 - offset), 0.)
    ceiling = torch.where(supported & (raw == 0), estimate.maximum(-offset), 1.)
    lower = floor.clamp_min(0).maximum(anchor - TOLERANCE)
    upper = ceiling.clamp_max(1).minimum(anchor + TOLERANCE)
    return estimate.maximum(lower).minimum(upper), lower <= upper


def projection_endpoints(raw, estimate, anchor):
    candidate, feasible = projection(raw, estimate, anchor)
    first = reference_masks(estimate)["vertical_edge"]
    second = reference_masks(anchor)["vertical_edge"]
    return candidate, feasible & first & second, feasible & (first | second)


class EdgeProjectionRadFlow(JointAxisDoseRadFlow):
    def __init__(self, parent, edge_amount):
        super().__init__(parent, parent.multiplier)
        self.edge_amount = edge_amount

    def correction_with_prior(self, raw, prior):
        estimate, initial, fixed = super().correction_with_prior(raw, prior)
        if self.edge_amount == 0:
            return estimate, initial, fixed
        active = long_column_active(self, raw, prior, estimate)
        if not active.any():
            return estimate, initial, fixed
        anchor = self.row.axis.base.bias(raw)[0].clamp(0, 1)
        candidate, agreement, _ = projection_endpoints(raw, estimate, anchor)
        output = torch.where(active & agreement, torch.lerp(estimate, candidate, self.edge_amount), estimate)
        return output, initial, fixed
