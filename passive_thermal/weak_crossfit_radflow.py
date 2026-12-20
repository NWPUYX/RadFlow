"""Verify weak axis correction on held-out image bands before applying it."""

import torch

from .gradient_row_study import gradient_row_update
from .long_column_radflow import LongColumnRadFlow
from .weak_additive import identity_route


def row_proposal(raw):
    return gradient_row_update(raw, raw, max_dn=6.)


def held_out_profile(band):
    """Use only triplets with visible samples and limit the influence of scene edges."""
    visible = (band > .5 / 255) & (band < 254.5 / 255)
    usable = visible[..., :-2, :] & visible[..., 1:-1, :] & visible[..., 2:, :]
    curvature = band.diff(n=2, dim=-2).masked_fill(~usable, torch.nan)
    lower = curvature.nanmedian(dim=-1, keepdim=True).values
    upper = -(-curvature).nanmedian(dim=-1, keepdim=True).values
    supported = usable.sum(-1, keepdim=True) >= max(1, band.size(-1) // 2)
    return ((lower + upper) / 2).nan_to_num().clamp(-6 / 255, 6 / 255), supported


def crossfit_amount(raw):
    """Fit on alternating bands and obtain a conservative held-band slope."""
    bands = raw.tensor_split(8, dim=-1)
    profiles = [held_out_profile(band) for band in bands]
    slopes = []
    for parity in (0, 1):
        trained = torch.cat(bands[parity::2], dim=-1)
        correction = row_proposal(trained).diff(n=2, dim=-2)
        for measured, supported in profiles[1-parity::2]:
            information = (correction.square() * supported).sum(dim=(-2, -1), keepdim=True)
            product = -(correction * measured * supported).sum(dim=(-2, -1), keepdim=True)
            # A band with no observable correction provides no support.
            slopes.append((product / information.clamp_min(1e-12)).clamp(0, 1))
    return torch.stack(slopes).quantile(.25, dim=0)


def checked_correction(raw, row, column):
    transposed = raw.transpose(-1, -2)
    corrected = raw + crossfit_amount(raw) * row + crossfit_amount(transposed) * column
    return corrected.clamp(0, 1)


def weak_route(pipeline, raw, prior, baseline):
    changed = (baseline != raw).any(dim=(-2, -1), keepdim=True)
    if not changed.any():
        return changed
    return changed & identity_route(pipeline.row.axis.base, raw, prior, raw)


class WeakCrossfitRadFlow(LongColumnRadFlow):
    def correction_with_prior(self, raw, prior):
        baseline, initial, fixed = super().correction_with_prior(raw, prior)
        active = weak_route(self, raw, prior, baseline)
        if not active.any():
            return baseline, initial, fixed
        row = row_proposal(raw)
        col = row_proposal(raw.transpose(-1, -2)).transpose(-1, -2)
        corrected = torch.where(active, checked_correction(raw, row, col), baseline)
        return corrected, initial, fixed
