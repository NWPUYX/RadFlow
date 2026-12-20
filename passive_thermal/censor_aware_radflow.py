"""Expose the selected saturated-pixel recovery through unified inference."""

from .axis_refinement import additive_mask
from .bidirectional_radflow import BidirectionalRadFlow
from .censored_recovery import censored_outputs


class CensorAwareRadFlow(BidirectionalRadFlow):
    def correction_with_prior(self, raw, prior):
        restored, original, fixed = super().correction_with_prior(raw, prior)
        if ((raw == 0) | (raw == 1)).any():
            active = additive_mask(self.row.axis.base, raw, prior) & (restored != raw).any(dim=(-2, -1), keepdim=True)
            restored = censored_outputs(raw, restored, active, directional=True)["dominant_axis"]
        return restored, original, fixed
