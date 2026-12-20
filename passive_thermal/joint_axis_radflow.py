"""Add one shared, bounded residual estimator to the strong additive path."""

from .long_column_radflow import MAX_DN, LongColumnRefiner, apply_long_column, long_column_active
from .weak_crossfit_radflow import WeakCrossfitRadFlow


JOINT_LIMIT_DN = 4.


class JointAxisRefiner(LongColumnRefiner):
    def forward(self, raw, restored):
        column = super().forward(raw, restored)
        row = super().forward(raw.transpose(-1, -2), restored.transpose(-1, -2)).transpose(-1, -2)
        return (JOINT_LIMIT_DN / MAX_DN) * (column + row)


class JointAxisRadFlow(WeakCrossfitRadFlow):
    def __init__(self, parent, refiner):
        super().__init__(parent.row, parent.strength, parent.evidence_threshold, parent.weak_threshold,
                         parent.long_column)
        self.joint_axis = refiner

    def correction_with_prior(self, raw, prior):
        baseline, initial, fixed = super().correction_with_prior(raw, prior)
        active = long_column_active(self, raw, prior, baseline)
        return apply_long_column(self.joint_axis, raw, baseline, active), initial, fixed
