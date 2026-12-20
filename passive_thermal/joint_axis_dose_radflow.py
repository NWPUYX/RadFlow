"""Expose a frozen, bounded multiplier for the learned joint-axis residual."""

from .joint_axis_radflow import JointAxisRadFlow
from .long_column_radflow import apply_long_column, long_column_active
from .weak_crossfit_radflow import WeakCrossfitRadFlow


class JointAxisDoseRadFlow(JointAxisRadFlow):
    def __init__(self, parent, multiplier):
        super().__init__(parent, parent.joint_axis)
        self.multiplier = multiplier

    def correction_with_prior(self, raw, prior):
        baseline, initial, fixed = WeakCrossfitRadFlow.correction_with_prior(self, raw, prior)
        active = long_column_active(self, raw, prior, baseline)
        corrected = apply_long_column(lambda x, y: self.multiplier * self.joint_axis(x, y),
                                      raw, baseline, active)
        return corrected, initial, fixed
