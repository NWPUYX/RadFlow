"""Integrate the selected RF46 severity rule into both inference paths."""

from .column_strength_study import column_adjustments
from .weak_aware_radflow import WeakAwareRadFlow


ADAPTIVE_COLUMN_SOURCES = (
    "adaptive_column_radflow.py", "column_strength_study.py", "censored_column_study.py", "column_gradient_study.py",
)


class AdaptiveColumnRadFlow(WeakAwareRadFlow):
    def correction_with_prior(self, raw, prior):
        restored, initial, fixed = super().correction_with_prior(raw, prior)
        adaptive = column_adjustments(self, raw, prior, restored, ("severity_200",))["severity_200"]
        return adaptive, initial, fixed
