"""Estimate repeatable additive stripe evidence across orthogonal image bands."""

from itertools import combinations

import torch


def coherent_axis_evidence(raw):
    """Return coherent second-difference amplitude in DN for each frame.

    Within a band, the orthogonal additive term disappears under the second
    difference. Cross-products retain structure shared by separate bands in
    expectation, while the lower quartile limits reliance on a few bands.
    """
    strengths = []
    for image in (raw, raw.transpose(-1, -2)):
        if min(image.shape[-2:]) < 8:
            strengths.append(image.new_zeros(len(image)))
            continue
        bands = torch.tensor_split(image.diff(n=2, dim=-1), 8, dim=-2)
        profiles = [band.median(dim=-2).values for band in bands]
        cross_power = torch.stack([
            (first * second).mean(dim=(-2, -1))
            for first, second in combinations(profiles, 2)
        ], dim=-1)
        strengths.append(cross_power.quantile(.25, dim=-1).clamp_min(0).sqrt() * 255)
    return torch.maximum(*strengths)


def reject_additive(raw, restored, active, score, threshold):
    rejected = active & (score <= threshold).view(-1, 1, 1, 1)
    return torch.where(rejected, raw, restored)
