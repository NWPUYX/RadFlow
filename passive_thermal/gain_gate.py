"""Estimate a contrast-only correction with a conservative column-level fallback."""

import torch
from torch import nn
from torch.nn import functional as F

from .gain_eval import observation_column_gate


def neighboring_sides(image):
    width = image.shape[-1]
    pad = F.pad(image, (4, 4, 0, 0), mode='reflect')
    left = F.avg_pool2d(pad[..., :width + 3], (1, 4), stride=1)
    right = F.avg_pool2d(pad[..., 5:], (1, 4), stride=1)
    return left, right


def evidence(bias_image, observed, *, bands=4):
    image = bias_image.clamp(0, 1)
    left, right = neighboring_sides(image)
    proxy, mismatch = (left + right) * .5, (left - right).abs()
    dy = image[..., 1:, :] - image[..., :-1, :]
    dp = proxy[..., 1:, :] - proxy[..., :-1, :]
    valid = (observed[..., 1:, :] > 0) & (observed[..., 1:, :] < 1)
    valid &= (observed[..., :-1, :] > 0) & (observed[..., :-1, :] < 1)
    weights = valid.to(image.dtype) / (.025 + mismatch[..., 1:, :])
    packed = torch.cat((weights, weights * dp.square(), weights * (dy - dp) * dp,
                        weights * (dy - dp).square()), dim=1)
    moments = [chunk.sum(-2).unbind(1) for chunk in packed.tensor_split(bands, dim=-2)]
    stack = torch.stack([torch.stack(block, dim=1) for block in moments], dim=1)
    count, contrast, cross, residual = stack.unbind(2)
    available_texture = (contrast / count.clamp_min(1e-5)).clamp_min(0).sqrt()
    slope = (cross / (contrast + count * 1e-4).clamp_min(1e-8)).clamp(-.40, .40)
    err = (residual / count.clamp_min(1e-5)).clamp_min(0).sqrt()
    shape = torch.cat((slope, available_texture, err), dim=1)
    anchor = bias_image.mean(-2, keepdim=True)
    center = anchor[:, 0, 0]
    features = torch.cat((shape, center[:, None], mismatch.mean(-2)), dim=1)
    return features, anchor, available_texture, slope


def heldout_evidence(bias_image, observed, cfg):
    """Fit one set of rows and require improvement against identity on the other."""
    image = bias_image.clamp(0, 1)
    center = image.diff(dim=-2)[:, 0]
    directions = torch.cat([side.diff(dim=-2) for side in neighboring_sides(image)], dim=1)
    good = (observed[:, :, 1:, :] > 0) & (observed[:, :, 1:, :] < 1)
    good &= (observed[:, :, :-1, :] > 0) & (observed[:, :, :-1, :] < 1)
    center = center[:, None]
    valid = good.to(image.dtype)
    moments = torch.cat((valid, valid * center.square(), valid * (directions - center) * center), dim=1)
    chunks = [group[..., :-1, :].sum(-2) for group in moments.tensor_split(cfg['bands'], dim=-2)]
    groups = torch.stack(chunks, dim=1)
    n, energy, covariance = groups[:, :, 0], groups[:, :, 1], groups[:, :, 2:]
    scale_delta = covariance / (energy[:, :, None] + n[:, :, None] * 1e-5).clamp_min(1e-8)
    floor = cfg['texture_floor_dn'] / 255
    textured = energy >= n.clamp_min(1) * floor**2
    left_right = (scale_delta[:, :, 0] - scale_delta[:, :, 1]).abs() <= cfg['max_side_difference']
    valid_band = textured & left_right
    band_delta = scale_delta.mean(2).clamp(-.18, .18)
    weighted = energy * valid_band
    parity = [slice(0, None, 2), slice(1, None, 2)]
    fits = [(weighted[:, part] * band_delta[:, part]).sum(1) / weighted[:, part].sum(1).clamp_min(1e-8)
            for part in parity]
    advantages = []
    for fit, other in zip(fits, parity[::-1], strict=True):
        # Compare the fitted contrast scale with unit scale against both references.
        optimum = scale_delta[:, other]
        improvement = 2 * fit[:, None, None] * optimum - fit[:, None, None].square()
        weight = weighted[:, other]
        advantages.append(((improvement * weight[:, :, None]).sum(1)
                           / weight.sum(1).clamp_min(1e-8)[:, None]).amin(1))
    advantage = torch.stack(advantages).amin(0)
    scale = 1 + (fits[0] + fits[1]) * .5 * cfg['shrink']
    gain = scale.reciprocal() - 1
    sufficiently_tested = valid_band[:, parity[0]].any(1) & valid_band[:, parity[1]].any(1)
    usable = sufficiently_tested & (advantage > cfg['heldout_advantage'])
    confidence = torch.where(usable, (advantage * 30).clamp(0., 5.), -20.)
    return gain, confidence, valid_band, band_delta


class GainGate(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        bands, width = cfg['bands'], cfg['width']
        self.predict = None
        if cfg.get('analytic'):
            return
        features = (6 if cfg.get('normalized_features') else 3) * bands + 2
        self.predict = nn.Sequential(
            nn.Conv1d(features, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, dilation=2, padding=4), nn.GELU(),
            nn.Conv1d(width, 2, 1),
        )
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, observed, bias_image):
        if self.cfg.get('analytic'):
            gain, confidence, available, slope = heldout_evidence(bias_image, observed, self.cfg)
            anchor = bias_image.mean(-2, keepdim=True)
            candidate = anchor + (bias_image - anchor) / (1 + gain[:, None, None, :])
            texture = available.to(bias_image.dtype)
            return candidate, gain, confidence, texture, slope
        features, anchor, texture, slope = evidence(bias_image, observed, bands=self.cfg['bands'])
        if self.cfg.get('normalized_features'):
            averaged_bias = F.avg_pool2d(bias_image, (4, 1), stride=(4, 1))
            averaged_observed = F.avg_pool2d(observed, (4, 1), stride=(4, 1))
            coarse, _, _, _ = evidence(averaged_bias, averaged_observed, bands=self.cfg['bands'])
            fine_parts, coarse_parts = features[:, :-2].chunk(3, dim=1), coarse[:, :-2].chunk(3, dim=1)
            features = torch.cat((*[value * scale for value, scale in zip(fine_parts, (8, 40, 40), strict=True)],
                                  *[value * scale for value, scale in zip(coarse_parts, (8, 40, 40), strict=True)],
                                  features[:, -2:]), dim=1)
        fit, confidence = self.predict(features).unbind(1)
        gain = .24 * fit.tanh()
        if self.cfg['prior_fraction']:
            prior = slope.median(dim=1).values
            gain = (gain + self.cfg['prior_fraction'] * prior).clamp(-.25, .25)
        candidate = anchor + (bias_image - anchor) / (1 + gain[:, None, None, :])
        if self.cfg.get('rescue_cap_dn'):
            core, _ = self.geometry(observed, bias_image, texture, slope)
            movement = candidate - bias_image
            peak = movement.abs().amax(-2, keepdim=True).clamp_min(1e-8)
            scale = (self.cfg['rescue_cap_dn'] / (255 * peak)).clamp(max=1)
            gain_scale = torch.where(core[:, None, None, :], 1., scale)
            candidate = bias_image + gain_scale * movement
        return candidate, gain, confidence, texture, slope

    def geometry(self, observed, bias_image, texture, slope):
        context = observation_column_gate(bias_image.clamp(0, 1),
                                          min_texture_spread_dn=self.cfg.get('column_spread_dn', 8.),
                                          protect_unresolved=self.cfg.get('protect_unresolved', False))
        text_evidence = (texture >= self.cfg['texture_floor_dn'] / 255).sum(1)
        dispersion = slope.std(dim=1, unbiased=False)
        geometry = context['column_usable'].flatten(1).clone()
        geometry &= (text_evidence >= self.cfg['min_bands']) & (dispersion <= self.cfg['max_dispersion'])
        nonsaturated = ((observed > 0) & (observed < 1)).float().mean(-2)[:, 0]
        geometry &= nonsaturated >= .80
        rescue = (nonsaturated >= .65) & (context['texture_spread_dn'].flatten(1) >= 4)
        return geometry, rescue

    def masks(self, observed, bias_image, prediction, threshold):
        _, _, confidence, texture, slope = prediction
        geometry, rescue = self.geometry(observed, bias_image, texture, slope)
        if self.cfg.get('rescue_cap_dn'):
            geometry |= rescue
        if self.cfg.get('frame_stripe_floor_dn'):
            offset_magnitude = (bias_image - observed).mean(-2)[:, 0].abs().median(-1).values * 255
            geometry &= offset_magnitude[:, None] >= self.cfg['frame_stripe_floor_dn']
        if self.cfg.get('analytic'):
            geometry &= confidence >= 0
        enabled = geometry & (confidence.sigmoid() >= threshold)
        return enabled[:, None, None, :], geometry[:, None, None, :]


def fallback(bias_image, candidate, enabled):
    return torch.where(enabled, candidate, bias_image)
