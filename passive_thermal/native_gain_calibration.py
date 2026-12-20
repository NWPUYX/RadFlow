"""Calibrate a single gain per detector column from disjoint row evidence."""

import torch
from torch import nn
from torch.nn.functional import avg_pool2d, gelu, pad


def band_moments(raw, reference, valid):
    count = valid.sum(-2).clamp_min(1)
    raw_center = raw - ((raw * valid).sum(-2) / count).unsqueeze(-2)
    ref_center = reference - ((reference * valid).sum(-2) / count).unsqueeze(-2)
    covariance = (raw_center * ref_center * valid).sum(-2) / count
    raw_energy = (raw_center.square() * valid).sum(-2) / count
    ref_energy = (ref_center.square() * valid).sum(-2) / count
    ridge = (2 / 255) ** 2
    slope = ((covariance + ridge) / (ref_energy + ridge)).clamp(.65, 1.45)
    contrast = ((raw_energy + ridge) / (ref_energy + ridge)).sqrt().clamp(.65, 1.45)
    correlation = (covariance / ((raw_energy + ridge) * (ref_energy + ridge)).sqrt()).clamp(-1, 1)
    return (slope.log(), contrast.log(), correlation, (ref_energy + ridge).sqrt(), valid.float().mean(-2))


def blind_side_means(values, valid, radius=5):
    """Return left and right evidence, excluding the complete target column."""
    def sided(data):
        width = data.size(-1)
        padded = pad(data, (radius, radius, 0, 0))
        left = avg_pool2d(padded[..., :width+radius-1], (1, radius), stride=1)
        right = avg_pool2d(padded[..., radius+1:], (1, radius), stride=1)
        return left, right

    totals = sided(values * valid)
    masses = sided(valid.to(values.dtype))
    return tuple((total / mass.clamp_min(1/radius), mass >= 2/radius)
                 for total, mass in zip(totals, masses, strict=True))


class NativeGainCalibrator(nn.Module):
    """Predict the affine sensor coefficient before constrained reconstruction."""

    def __init__(self, width=48, *, neighbor_evidence=False):
        super().__init__()
        self.neighbor_evidence = neighbor_evidence
        self.stem = nn.Conv1d(80 if neighbor_evidence else 40, width, 1)
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in (1, 3, 7))
        self.out = nn.Conv1d(width, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, observed, prior):
        base = prior.clamp(0, 1)
        valid = (observed > 1 / 255) & (observed < 254 / 255)
        features, side_features = [], []
        for raw, ref, mask in zip(
                observed.tensor_split(4, dim=-2), base.tensor_split(4, dim=-2),
                valid.tensor_split(4, dim=-2), strict=True):
            features.extend(band_moments(raw, ref, mask))
            raw_gradient = raw.diff(dim=-2)
            gradient_valid = mask[..., 1:, :] & mask[..., :-1, :]
            features.extend(band_moments(raw_gradient, ref.diff(dim=-2), gradient_valid))
            if self.neighbor_evidence:
                for reference, available in blind_side_means(raw_gradient, gradient_valid):
                    side_features.extend(band_moments(raw_gradient, reference, gradient_valid & available))
        value = gelu(self.stem(torch.cat(features + side_features, dim=1)))
        for layer in self.layers:
            value = value + .5 * gelu(layer(value))
        return (.30 * self.out(value).tanh()).exp().unsqueeze(-2)
