"""Expose the validated weak correction on rejected dual-axis inputs."""

import torch

from .censor_aware_radflow import CensorAwareRadFlow
from .weak_additive import bounded_estimate, dual_coherence, identity_route


class WeakAwareRadFlow(CensorAwareRadFlow):
    def __init__(self, row_pipeline, strength, evidence_threshold, weak_threshold):
        super().__init__(row_pipeline, strength, evidence_threshold)
        self.weak_threshold = weak_threshold

    def correction_with_prior(self, raw, prior):
        restored, initial, fixed = super().correction_with_prior(raw, prior)
        active = identity_route(self.row.axis.base, raw, prior, restored)
        if active.any():
            active = active & (dual_coherence(raw) > self.weak_threshold).view(-1, 1, 1, 1)
            if active.any():
                corrected = (raw + .5 * bounded_estimate(raw)).clamp(0, 1)
                restored = torch.where(active, corrected, restored)
        return restored, initial, fixed
