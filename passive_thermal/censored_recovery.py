"""Restore only saturated sensor samples with supported additive inequalities."""

import torch
from torch.nn import functional as F


def axis_fit(raw, corrected):
    """Fit the applied additive field from unclipped observation/output pairs."""
    margin = .5 / 255
    valid = (raw > margin) & (raw < 1 - margin) & (corrected > margin) & (corrected < 1 - margin)
    residual = raw - corrected
    nrow = valid.sum(-1, keepdim=True)
    ncol = valid.sum(-2, keepdim=True)
    row = torch.zeros_like(nrow, dtype=raw.dtype)
    column = torch.zeros_like(ncol, dtype=raw.dtype)
    for _ in range(6):
        row = ((residual - column) * valid).sum(-1, keepdim=True) / nrow.clamp_min(1)
        column = ((residual - row) * valid).sum(-2, keepdim=True) / ncol.clamp_min(1)
    supported = (nrow >= max(2, raw.size(-1) // 8)) & (ncol >= max(2, raw.size(-2) // 8))
    return row + column, supported


def vertical_guide(corrected, valid):
    """Use the closest scale with enough uncensored evidence in that column."""
    guide = corrected
    chosen = torch.zeros_like(valid)
    admitted = valid.to(corrected.dtype)
    values = torch.cat((corrected * admitted, admitted), dim=1)
    for radius in (1, 4, 13, 40):
        width = 2 * radius + 1
        total, weight = F.avg_pool2d(values, (width, 1), stride=1, padding=(radius, 0)).chunk(2, dim=1)
        usable = (weight >= max(.25, 2 / width)) & ~chosen
        guide = torch.where(usable, total / weight.clamp_min(1e-8), guide)
        chosen = chosen | usable
    return guide


def axis_witness(corrected, valid, admissible_min, admissible_max):
    """Find corroborated left/right support and score agreement at its first scale."""
    width = corrected.size(-1)
    admitted = valid.to(corrected.dtype)
    inputs = torch.cat((corrected * admitted, admitted), dim=1)
    best = torch.full_like(corrected, float("inf"))
    guide = corrected
    for radius in (2, 4, 8, 16, 32):
        extended = F.pad(inputs, (radius, radius, 0, 0))
        left = F.avg_pool2d(extended[..., :width + radius - 1], (1, radius), stride=1)
        right = F.avg_pool2d(extended[..., radius + 1:], (1, radius), stride=1)
        sl, wl = left.chunk(2, dim=1)
        sr, wr = right.chunk(2, dim=1)
        vl, vr = sl / wl.clamp_min(1e-8), sr / wr.clamp_min(1e-8)
        disagreement = (vl - vr).abs()
        center = (vl + vr) / 2
        supported = (torch.minimum(wl, wr) >= max(2 / radius, .25)) & (disagreement <= 4 / 255)
        compatible = (center >= admissible_min - 1 / 255) & (center <= admissible_max + 1 / 255)
        accept = supported & compatible & ~best.isfinite()
        guide = torch.where(accept, center, guide)
        best = torch.where(accept, disagreement + radius * (.25 / 255), best)
    return guide, best


def censored_outputs(raw, corrected, active, *, directional=False):
    estimates = {"bound": corrected, "vertical": corrected}
    if directional:
        estimates.update(cross_fill=corrected, dominant_axis=corrected)
    if not (active & ((raw == 0) | (raw == 1))).any():
        return estimates
    offset, supported = axis_fit(raw, corrected)
    margin = .5 / 255
    low = active & supported & (raw == 0) & (offset < -margin)
    high = active & supported & (raw == 1) & (offset > margin)
    if not (low | high).any():
        return estimates
    cap = (-offset + margin).clamp(0, 1)
    floor = (1 - offset - margin).clamp(0, 1)
    valid = (raw > 0) & (raw < 1)
    guide = vertical_guide(corrected, valid)
    sources = {"bound": corrected, "vertical": guide}
    if directional:
        lo = torch.where(high, floor, 0.)
        hi = torch.where(low, cap, 1.)
        horizontal, horizontal_score = axis_witness(corrected, valid, lo, hi)
        _, vertical_score = axis_witness(*(value.transpose(-1, -2) for value in (corrected, valid, lo, hi)))
        vertical_score = vertical_score.transpose(-1, -2)
        sources["cross_fill"] = torch.where(horizontal_score.isfinite() & ~vertical_score.isfinite(), horizontal, guide)
        sources["dominant_axis"] = torch.where(horizontal_score < vertical_score, horizontal, guide)
    for name, sample in sources.items():
        constrained = torch.where(low, sample.minimum(cap), sample.maximum(floor))
        estimates[name] = torch.where(low | high, constrained, corrected)
    return estimates
