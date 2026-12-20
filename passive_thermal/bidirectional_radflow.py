"""Freeze the bounded row and column updates in one inference operator."""

import torch

from .axis_refinement import additive_mask
from .evidence_radflow import EvidenceGatedRadFlow
from .gradient_row_study import gradient_row_update


class BidirectionalRadFlow(EvidenceGatedRadFlow):
    def correction_with_prior(self, raw, prior):
        corrected, initial, fixed = super().correction_with_prior(raw, prior)
        active = additive_mask(self.row.axis.base, raw, prior)
        active = active & (corrected != raw).any(dim=(-2, -1), keepdim=True)
        if active.any():
            delta = gradient_row_update(raw.transpose(-1, -2), corrected.transpose(-1, -2)).transpose(-1, -2)
            corrected = torch.where(active, (corrected + delta).clamp(0, 1), corrected)
        return corrected, initial, fixed
