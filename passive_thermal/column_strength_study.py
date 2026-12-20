"""Use measured dual-axis strength to scale the bounded RF45 column residual."""

import math

import torch

from .axis_refinement import additive_mask
from .bidirectional_radflow import BidirectionalRadFlow
from .censored_column_study import column_residuals, main as probe
from .censored_recovery import censored_outputs
from .gradient_row_study import LAGS, LAG_WEIGHTS
from .weak_additive import dual_coherence


PROBES = ("rf45_fixed", "severity_150", "severity_200")


def residual_gains(coherence):
    """Calibrate severity with the i.i.d. second-difference variance factor."""
    excess = (coherence / math.sqrt(6) - 6.).clamp_min(0)
    return {"rf45_fixed": (coherence >= 6.).to(coherence.dtype),
            "severity_150": (excess / 6.).clamp_max(1.5),
            "severity_200": (excess / 4.).clamp_max(2.)}


def column_adjustments(pipeline, raw, prior, restored, options=PROBES, *, lags=LAGS, lag_weights=LAG_WEIGHTS):
    base = pipeline.row.axis.base
    clipped = ((raw == 0) | (raw == 1)).float().mean(dim=(-2, -1), keepdim=True)
    active = additive_mask(base, raw, prior) & (clipped >= .005) & (restored != raw).any(dim=(-2, -1), keepdim=True)
    result = dict.fromkeys(options, restored)
    if not active.any():
        return result
    scales = residual_gains(dual_coherence(raw))
    gains = {name: scales[name].view(-1, 1, 1, 1) for name in options}
    if not any((active & (scale > 0)).any() for scale in gains.values()):
        return result
    before_fill = BidirectionalRadFlow.correction_with_prior(pipeline, raw, prior)[0]
    update = column_residuals(raw, before_fill, lags=lags, lag_weights=lag_weights)["corroborated"]
    for name, scale in gains.items():
        keep = active & (scale > 0)
        if keep.any():
            adjusted = (before_fill + scale * update).clamp(0, 1)
            filled = censored_outputs(raw, adjusted, keep, directional=True)["dominant_axis"]
            result[name] = torch.where(keep, filled, restored)
    return result


def controls(pipeline, raw, prior):
    restored, _, fixed = pipeline.correction_with_prior(raw, prior)
    return {"packed": restored, "projection": fixed, **column_adjustments(pipeline, raw, prior, restored)}


if __name__ == "__main__":
    probe(controls, PROBES, "column_strength_probe")
