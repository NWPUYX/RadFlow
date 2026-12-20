"""Separate the identifiable additive reconstruction from native affine inversion."""

import torch
from torch import nn

from .unified_radflow import AxisEvidence, UnifiedRadFlow, axis_terms, curvature, projection


class AxisCompletion(nn.Module):
    """Estimate only the missing zero-mean profiles from the invariant image."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 5, padding=2), nn.GELU(),
                                      nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
        self.profile = nn.Sequential(nn.Conv1d(64, 32, 7, padding=3), nn.GELU(),
                                     nn.Conv1d(32, 32, 7, dilation=4, padding=12), nn.GELU(),
                                     nn.Conv1d(32, 1, 1))
        nn.init.zeros_(self.profile[-1].weight)
        nn.init.zeros_(self.profile[-1].bias)

    def estimate(self, features):
        bands = [value.mean(-2) for value in features.chunk(4, dim=-2)]
        profile = .16 * self.profile(torch.cat(bands, dim=1)).tanh()
        return profile - profile.mean(-1, keepdim=True)

    def forward(self, observation):
        fixed = projection(observation)
        latent = self.features((fixed - .5) * 4)
        column = self.estimate(latent).unsqueeze(-2)
        row = self.estimate(latent.transpose(-1, -2)).unsqueeze(-1)
        return (fixed + column + row).clamp(0, 1)


class RoutedRadFlow(UnifiedRadFlow):
    def __init__(self, class_counts, encoder_path):
        super().__init__(class_counts, encoder_path)
        self.axis = AxisEvidence()
        del self.axis.mix
        self.completion = AxisCompletion()
        self.gate = nn.Sequential(nn.Linear(72, 48), nn.GELU(), nn.Linear(48, 3))

    def classify(self, raw, prior):
        difference = raw - prior
        raw_c, raw_r = axis_terms(raw)
        prior_c, prior_r = axis_terms(difference)

        def encode(image, change, line, suggested):
            line, suggested = line.squeeze(-2), suggested.squeeze(-2)
            features = [line, suggested, curvature(line), curvature(suggested), image.mean(-2) - 0.5]
            for band, delta in zip(image.chunk(4, dim=-2), change.chunk(4, dim=-2), strict=True):
                features.extend((curvature(band.mean(-2)), delta.mean(-2),
                                 band.var(-2, unbiased=False).clamp_min(1e-8).sqrt()))
            return self.axis.local(torch.cat(features, dim=1) * 16).mean(-1)

        def magnitude(value):
            return value.abs().mean((-2, -1)) * 16

        col_features = encode(raw, difference, raw_c, prior_c)
        row_features = encode(raw.transpose(-1, -2), difference.transpose(-1, -2),
                              raw_r.transpose(-1, -2), prior_r.transpose(-1, -2))
        stats = [magnitude(curvature(value)) for value in
                 (raw_c, raw_r.transpose(-1, -2), prior_c, prior_r.transpose(-1, -2))]
        stats.extend((magnitude(difference), magnitude(projection(difference)),
                      (raw <= 0).float().mean((-2, -1)), (raw >= 1).float().mean((-2, -1))))
        return self.gate(torch.cat([col_features, row_features, *stats], dim=1))

    def choices(self, raw, prior):
        raw, prior = raw.float(), prior.float()
        route = self.classify(raw, prior)
        additive = self.completion(raw)
        choices = torch.stack((raw, additive, prior), dim=1)
        probability = route.softmax(dim=1)
        acceptance = probability[:, 1:].sum(dim=1)
        branch = probability[:, 1:].argmax(dim=1) + 1
        selected = torch.where(acceptance > self.threshold, branch, 0)
        item = torch.arange(len(raw), device=raw.device)
        hard_result = choices[item, selected]
        if self.training:
            # The forward value remains a real route. The soft value supplies the
            # gradient for the routing decision without training branch-specific heads.
            soft_route = probability[..., None, None, None]
            surrogate = ((soft_route - soft_route.detach()) * choices.detach()).sum(dim=1)
            hard_result = hard_result + surrogate
        return hard_result, choices[item, branch], additive, route, acceptance, selected

    def correct(self, raw, prior):
        restored, candidate, _, route, acceptance, _ = self.choices(raw, prior)
        return restored, candidate, torch.logit(acceptance.clamp(1e-7, 1 - 1e-7))[:, None], route
