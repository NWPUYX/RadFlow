"""Estimate a coarse thermal scene directly from a single observation."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_mean import independent_sides
from .scene_reference import FrozenSceneRefinement, coarse_block, long_columns, split_supported


def resize_like(value, target):
    return F.interpolate(value, size=target.shape[-2:], mode='bilinear', align_corners=False)


def column_affine(raw, reference, valid):
    """Ridge fit a positive sensor gain and intercept using usable row evidence."""
    count = valid.sum(-2, keepdim=True).clamp_min(1.)
    raw_mean = (raw * valid).sum(-2, keepdim=True) / count
    scene_mean = (reference * valid).sum(-2, keepdim=True) / count
    center = reference - scene_mean
    covariance = ((raw - raw_mean) * center * valid).sum(-2, keepdim=True) / count
    variance = (center.square() * valid).sum(-2, keepdim=True) / count
    ridge = .035 ** 2
    slope = ((covariance + ridge) / (variance + ridge)).clamp(.78, 1.22)
    enable = count >= .4 * raw.size(-2)
    gain = torch.where(enable, slope, 1.)
    intercept = torch.where(enable, raw_mean - gain * scene_mean, 0.)
    return gain, intercept


def raw_sensor_view(pooled, radius, affine):
    padded = F.pad(pooled, (radius, radius, 0, 0), mode='reflect')
    windows = padded.unfold(-1, 2 * radius + 1, 1)
    excluded = torch.cat((windows[..., :radius], windows[..., radius+1:]), -1)
    neighbors = excluded.median(-1).values
    offset = (pooled - neighbors).median(-2, keepdim=True).values.clamp(-.20, .20)
    offset = offset - offset.median(-1, keepdim=True).values
    corrected = pooled - offset
    slope = torch.ones_like(offset)
    if affine:
        interior = ((pooled > .008) & (pooled < .992)).to(pooled.dtype)
        slope, intercept = column_affine(pooled, neighbors, interior)
        corrected = torch.lerp(corrected, (pooled - intercept.clamp(-.20, .20)) / slope, .65)
    return corrected.clamp(0, 1), offset, slope


def spectral_bands(width, device):
    frequency = torch.arange(width // 2 + 1, device=device)
    cutoffs = torch.tensor((.15, .4, .7, 1.), device=device) * (width // 32)
    previous = F.pad(cutoffs[:-1], (1, 0))
    return (frequency[None] > previous[:, None]) & (frequency[None] <= cutoffs[:, None])


def calibrated_levels(difference, weights):
    width = difference.size(-1)
    gains = torch.as_tensor(weights, device=difference.device, dtype=difference.dtype)
    spectrum = torch.fft.rfft(difference.mean(-2, keepdim=True))
    response = gains @ spectral_bands(width, difference.device).to(gains.dtype)
    return torch.fft.irfft(spectrum * response, n=width)


class ObservationAnchor(nn.Module):
    """Radiometry and scene features computed from the raw input alone."""

    def __init__(self, cfg):
        super().__init__()
        self.stride = cfg['stride']
        self.robust_raw = cfg.get('robust_raw', 0)
        self.sensor_affine = cfg.get('sensor_affine', False)
        self.factorized = cfg.get('factorized', False)
        width = cfg['width']
        self.stem = nn.Sequential(nn.Conv2d(12 + 3 * bool(self.robust_raw), width, 3, padding=1), nn.GELU(),
                                  coarse_block(width, 1))
        self.middle = coarse_block(width, 2)
        self.context = nn.Sequential(coarse_block(width, 2), coarse_block(width, 3))
        self.decode = nn.Sequential(nn.Conv2d(3 * width, width, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        self.level = None
        if self.factorized:
            self.level = nn.Sequential(nn.Conv1d(3 * width, width, 5, padding=2), nn.GELU(),
                                       nn.Conv1d(width, width, 5, dilation=3, padding=6), nn.GELU(),
                                       nn.Conv1d(width, 1, 5, padding=2))
            nn.init.zeros_(self.level[-1].weight)
            nn.init.zeros_(self.level[-1].bias)

    def pool(self, value):
        return F.avg_pool2d(value, self.stride, stride=self.stride)

    def forward(self, observed):
        native_columns = F.avg_pool2d(observed, (self.stride, 1), stride=(self.stride, 1))
        coarse = self.pool(observed)
        left, right = independent_sides(native_columns, 7)
        neighbor = (left + right) * .5
        compress = lambda value: F.avg_pool2d(value, (1, self.stride), stride=(1, self.stride))
        narrow_left, narrow_right = independent_sides(native_columns, 3)
        centered = native_columns - native_columns.mean(-2, keepdim=True)
        vertical = F.pad(native_columns.diff(dim=-2), (0, 0, 1, 0))
        features = (coarse, compress(narrow_left), compress(narrow_right), compress(left), compress(right),
                    compress(centered), compress(vertical) * 5, compress(vertical.abs()) * 5,
                    compress((native_columns - neighbor).abs()) * 5,
                    self.pool((observed <= 0).to(coarse.dtype)), self.pool((observed >= 1).to(coarse.dtype)),
                    compress((left - right).abs()) * 3)
        base = compress(neighbor)
        if self.robust_raw:
            corrected, offset, slope = raw_sensor_view(native_columns, self.robust_raw, self.sensor_affine)
            base = compress(corrected)
            features += (base, compress(offset.expand_as(native_columns)) * 5,
                         compress(slope.expand_as(native_columns) - 1.))
        features = torch.cat(features, dim=1)
        fine = self.stem(features)
        middle = self.middle(F.avg_pool2d(fine, 2))
        wide = self.context(F.avg_pool2d(middle, 2))
        context = torch.cat((fine, resize_like(middle, fine), resize_like(wide, fine)), 1)
        field = self.decode(context)
        if self.level is not None:
            level = base.mean(-2, keepdim=True) + .18 * self.level(context.mean(-2)).unsqueeze(-2).tanh()
            raw_detail = coarse - coarse.mean(-2, keepdim=True)
            residual = .065 * field.tanh()
            return (level + raw_detail + residual - residual.mean(-2, keepdim=True)).clamp(0, 1)
        return (base + .18 * field.tanh()).clamp(0, 1)


class ObservationReference(FrozenSceneRefinement):
    """Apply an independently predicted scene only inside RF11's hard support."""

    def __init__(self, cfg, parent_state, *, device):
        super().__init__(cfg, parent_state, device=device)
        self.anchor = ObservationAnchor(cfg).to(device)

    def reference(self, observed):
        if self.cfg.get('analytic_reference'):
            return self.anchor.pool(observed)
        predicted = self.anchor(observed)
        if not self.training and self.cfg.get('reflect'):
            predicted = (predicted + self.anchor(observed.flip((-1,))).flip((-1,))) * .5
        return predicted

    def from_anchor(self, observed, prior, free, reference, displacement=None):
        cfg = self.cfg
        scene = prior.clamp(0, 1)
        difference = resize_like(reference - self.anchor.pool(scene), scene)
        dc_field = difference
        if cfg.get('band_weights') is not None:
            dc_field = calibrated_levels(difference, cfg['band_weights'])
        ac_field = difference
        if cfg.get('affine_ac'):
            coarse_native = resize_like(reference, scene)
            smooth = lambda value: F.avg_pool2d(value, (11, 1), stride=1, padding=(5, 0), count_include_pad=False)
            observed_smooth = smooth(observed)
            valid = ((observed > .008) & (observed < .992)).to(scene.dtype)
            valid = (smooth(valid) > .97).to(scene.dtype)
            gain, _ = column_affine(observed_smooth, coarse_native, valid)
            native_detail = (observed - observed_smooth) / gain - (scene - smooth(scene))
            ac_field = ac_field + cfg['affine_ac'] * valid * native_detail.clamp(-.06, .06)
        direction = None
        if cfg.get('static_reallocation') or cfg.get('redistribution_strength'):
            usable = (free > 0).to(free.dtype)
            applied = usable * displacement
            uniform = usable * applied.mean(-2, keepdim=True) / usable.mean(-2, keepdim=True).clamp_min(.25)
            direction = uniform - applied
            ac_field = ac_field + cfg.get('static_reallocation', 0.) * direction
        power = cfg.get('support_power', 1.)
        if power != 1.:
            free = torch.where(free > 0, free.pow(power), 0.)
        if dc_field.size(-2) == 1:
            dc_field = dc_field.expand_as(scene)
        support_scale = None
        if cfg.get('dc_support_floor'):
            fraction = (free > 0).float().mean(-2, keepdim=True)
            threshold = cfg['dc_support_floor']
            support_scale = ((fraction - threshold) / (1 - threshold)).clamp(0, 1)
            radius = cfg.get('dc_support_smooth', 0)
            if radius:
                padded = F.pad(support_scale, (radius, radius, 0, 0), mode='replicate')
                low_support = F.avg_pool2d(padded, (1, 2 * radius + 1), stride=1)
                long_field = long_columns(dc_field.mean(-2, keepdim=True), cfg['wavelength'])
                dc_field = (long_field * low_support).expand_as(scene)
                support_scale = None
        dc, ac = split_supported(dc_field, free, wavelength=cfg['wavelength'], dc_cap=cfg['dc_cap_dn'] / 255.,
                                 ac_cap=cfg['ac_cap_dn'] / 255., min_free=cfg['min_free'], ac_field=ac_field)
        if support_scale is not None:
            dc = dc * support_scale
        if cfg.get('redistribution_strength'):
            usable_fraction = usable.mean(-2, keepdim=True)
            safe_direction = direction * (usable_fraction >= .25)
            ac = ac + cfg['redistribution_strength'] * safe_direction
        return dc, ac

    def proposal(self, observed, bias, prior, free, displacement=None):
        consensus = self.cfg.get('dc_consensus_dn')
        if not consensus:
            return self.from_anchor(observed, prior, free, self.reference(observed), displacement)
        anchor = self.anchor(observed)
        peer = self.anchor(observed.flip((-1,))).flip((-1,))
        target = (anchor + peer) * .5 if self.cfg.get('reflect') else anchor
        dc, ac = self.from_anchor(observed, prior, free, target, displacement)
        diff = resize_like((anchor-peer).mean(-2, keepdim=True), prior[..., :1, :])
        discrepancy = long_columns(diff, self.cfg['wavelength']) * (255 / consensus)
        return dc / (1 + discrepancy.square()), ac
