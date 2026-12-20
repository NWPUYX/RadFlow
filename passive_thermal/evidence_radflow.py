"""Use the calibrated recovery veto for both public inference entry points."""

from .additive_evidence import coherent_axis_evidence, reject_additive
from .axis_refinement import additive_mask
from .gradient_row import GradientRowRadFlow


class EvidenceGatedRadFlow(GradientRowRadFlow):
    def __init__(self, row_pipeline, strength, threshold):
        super().__init__(row_pipeline, strength)
        self.evidence_threshold = threshold

    def correction_with_prior(self, raw, prior):
        restored, initial, fixed = super().correction_with_prior(raw, prior)
        active = additive_mask(self.row.axis.base, raw, prior)
        if active.any():
            restored = reject_additive(raw, restored, active, coherent_axis_evidence(raw), self.evidence_threshold)
        return restored, initial, fixed
