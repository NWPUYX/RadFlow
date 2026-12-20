"""Confirm weak dual-axis offsets using repeatability in spatially separate bands."""

from itertools import combinations

import torch

from .gradient_row_study import gradient_row_update


def dual_coherence(raw, *, with_density=False):
    """Return the weaker axis's coherence, optionally weighted by profile density."""
    if min(raw.shape[-2:]) < 8:
        zero = raw.new_zeros(len(raw))
        return (zero, zero) if with_density else zero
    strengths = []
    dense_strengths = []
    for image in (raw, raw.transpose(-1, -2)):
        bands = torch.tensor_split(image.diff(n=2, dim=-1), 8, dim=-2)
        profiles = [band.median(dim=-2).values for band in bands]
        covariance = torch.stack([(first * second).mean(dim=(-2, -1))
                                  for first, second in combinations(profiles, 2)], dim=-1)
        strength = covariance.quantile(.25, dim=-1).clamp_min(0).sqrt() * 255
        strengths.append(strength)
        if with_density:
            traces = torch.stack(profiles)
            consensus = (traces.median(dim=0).values - (-traces).median(dim=0).values) / 2
            power = consensus.square()
            density = power.mean(dim=(-2, -1)).square() / power.square().mean(dim=(-2, -1)).clamp_min(1e-20)
            dense_strengths.append(strength * density.sqrt())
    weak = torch.minimum(*strengths)
    return (weak, torch.minimum(*dense_strengths)) if with_density else weak


def identity_route(base, raw, prior, restored):
    confidence = base.candidate.classify(raw, prior).softmax(dim=1)[:, 1:].sum(dim=1)
    return ((confidence <= base.candidate.threshold).view(-1, 1, 1, 1) &
            (restored == raw).all(dim=(-2, -1), keepdim=True))


def bounded_estimate(raw):
    vertical = gradient_row_update(raw, raw, max_dn=6.)
    transposed = raw.transpose(-1, -2)
    horizontal = gradient_row_update(transposed, transposed, max_dn=6.).transpose(-1, -2)
    return vertical + horizontal


def weak_adjustments(base, raw, prior, restored, threshold):
    """Apply this probe only to true identity routes with dual-axis support."""
    results = {"weak_050": restored, "weak_100": restored}
    eligible = identity_route(base, raw, prior, restored)
    if not eligible.any():
        return results
    eligible = eligible & (dual_coherence(raw) > threshold).view(-1, 1, 1, 1)
    if not eligible.any():
        return results
    estimate = bounded_estimate(raw)
    for name, scale in (("weak_050", .5), ("weak_100", 1.)):
        results[name] = torch.where(eligible, (raw + scale * estimate).clamp(0, 1), restored)
    return results


def calibrated_adjustments(base, raw, prior, restored, thresholds):
    arms = ("coherence", "dense_coherence")
    results = dict.fromkeys(arms, restored)
    eligible = identity_route(base, raw, prior, restored)
    if not eligible.any():
        return results
    scores = dual_coherence(raw, with_density=True)
    passing = {arm: eligible & (score > thresholds[arm]).view(-1, 1, 1, 1)
               for arm, score in zip(arms, scores, strict=True)}
    if not any(mask.any() for mask in passing.values()):
        return results
    corrected = (raw + .5 * bounded_estimate(raw)).clamp(0, 1)
    return {arm: torch.where(mask, corrected, restored) for arm, mask in passing.items()}
