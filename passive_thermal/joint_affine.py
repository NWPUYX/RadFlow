"""Diagnose joint affine inversion while preserving the frozen pixel guard."""

import torch
from torch import nn
from torch.nn.functional import gelu

from .native_detail import zero_level_box
from .native_gain_calibration import blind_side_means
from .scene_reference import long_columns


def project_affine_candidate(candidate, prior, active, strength, cap, kind):
    base = prior.clamp(0, 1)
    update = (candidate - base) * active * strength
    if kind == 'joint_full':
        correction = update.clamp(-cap, cap)
    elif kind == 'joint_level':
        correction = zero_level_box(torch.zeros_like(update), base, active, cap,
                                    target_mean=update.mean(-2, keepdim=True))
    elif kind == 'joint_centered':
        correction = zero_level_box(update, base, active, cap)
    else:
        raise ValueError(f'Unknown affine projection: {kind}')
    return torch.where(active, (base + correction).clamp(0, 1), prior)


def paired_offset_disagreement(decoded, offset, other_decoded, other_offset, common):
    """Match the identifiable offset difference on rows measured in both views."""
    count = common.sum(-2, keepdim=True)
    eligible = count >= .25 * common.size(-2)
    observed_delta = ((decoded-other_decoded)*common).sum(-2, keepdim=True) / count.clamp_min(1)
    error = ((offset-other_offset-observed_delta)*255).square()
    return (error*eligible).sum() / eligible.sum().clamp_min(1)


class ColumnOffsetCalibrator(nn.Module):
    """Predict the measurable column offset relative to a robust row reference."""

    def __init__(self, width=48, *, neighbor_context=False):
        super().__init__()
        self.neighbor_context = neighbor_context
        self.stem = nn.Conv1d(87 if neighbor_context else 23, width, 1)
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2*d, dilation=d) for d in (1, 3, 9))
        self.out = nn.Conv1d(width, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, residual, prior, gain, offset, active):
        support_rate = active.float().mean(-2)
        features, contextual = [gain.squeeze(-2)-1, offset.squeeze(-2), support_rate], []
        for error, reference, valid in zip(residual.tensor_split(4, dim=-2), prior.tensor_split(4, dim=-2),
                                          active.tensor_split(4, dim=-2), strict=True):
            count = valid.sum(-2).clamp_min(1)
            level = (error * valid).sum(-2) / count
            spread = (((error - level.unsqueeze(-2)).square()*valid).sum(-2)/count + 1e-8).sqrt()
            radiance = (reference*valid).sum(-2)/count
            gradient = reference.diff(dim=-2).abs().mean(-2)
            features.extend((level, spread, radiance, gradient, valid.float().mean(-2)))
            if self.neighbor_context:
                decoded = (reference + error - offset).clamp(-.1, 1.1)
                for radius in (3, 9):
                    for side, available in blind_side_means(decoded, valid, radius):
                        compared = available & valid
                        measure = compared.sum(-2).clamp_min(1)
                        difference = decoded - side
                        shift = (difference * compared).sum(-2) / measure
                        centered = difference - shift.unsqueeze(-2)
                        mismatch = ((centered.square()*compared).sum(-2)/measure + 1e-8).sqrt()
                        side_minus_prior = ((side-reference)*compared).sum(-2)/measure
                        contextual.extend((shift, mismatch, side_minus_prior, compared.float().mean(-2)))
        value = gelu(self.stem(torch.cat(features + contextual, dim=1)))
        for layer in self.layers:
            value = value + .5 * gelu(layer(value))
        delta = .16 * self.out(value).tanh()
        frame_level = (delta * support_rate).sum(-1, keepdim=True) / support_rate.sum(-1, keepdim=True).clamp_min(1)
        return offset + (delta - frame_level).unsqueeze(-2)


class BlindColumnScene(nn.Module):
    """Infer scene radiance before reading any pixel of the target column."""

    def __init__(self, width=24):
        super().__init__()
        self.stem = nn.Conv2d(12, width, 1)
        self.context = nn.Sequential(nn.Conv2d(width, width, (7, 1), padding=(3, 0), groups=width),
                                     nn.GELU(), nn.Conv2d(width, width, 1), nn.GELU(),
                                     nn.Conv2d(width, width, (9, 1), padding=(8, 0), dilation=(2, 1), groups=width),
                                     nn.GELU())
        self.readout = nn.Conv2d(width, 7, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, observed):
        valid = (observed > 1 / 255) & (observed < 254 / 255)
        candidates = [side for radius in (3, 7, 15) for side in blind_side_means(observed, valid, radius)]
        values = torch.cat([value for value, _ in candidates], dim=1)
        available = torch.cat([mask for _, mask in candidates], dim=1)
        features = gelu(self.stem(torch.cat((values*available, available), dim=1)))
        prediction = self.readout(features + self.context(features))
        weights = prediction[:, :6].masked_fill(~available, -1e4).softmax(dim=1) * available
        fused = (weights * values).sum(dim=1, keepdim=True)
        signal = (fused + .12 * prediction[:, 6:].tanh()).clamp(0, 1)
        covered = available.any(dim=1, keepdim=True)
        return signal, covered


class JointNativeAffine(nn.Module):
    def __init__(self, cfg, baseline, option):
        super().__init__()
        self.cfg = cfg
        self.baseline = baseline.eval().requires_grad_(False)
        self.baseline_option = option
        self.spectral_prior = None
        self.spectral_residual = None
        if cfg.get('spectral_column_prior'):
            from .spectral_column_prior import SpectralColumnPrior
            self.spectral_prior = SpectralColumnPrior(sigma=cfg.get('column_noise_sigma', .053)).to(cfg['device'])
        if cfg.get('spectral_residual_prior'):
            from .spectral_column_prior import SpectralResidualPrior
            self.spectral_residual = SpectralResidualPrior().to(cfg['device'])
        self.blind_scene = BlindColumnScene(cfg.get('blind_scene_width', 24)).to(cfg['device']) if (
            cfg.get('blind_column_scene')) else None
        self.offset_model = ColumnOffsetCalibrator(cfg.get('offset_width', 48), neighbor_context=cfg.get(
            'joint_offset_neighbor_context', False)).to(cfg['device']) if (
            cfg.get('joint_bias_calibration') and self.blind_scene is None) else None

    def train(self, mode=True):
        super().train(mode)
        self.baseline.eval()
        return self

    @torch.no_grad()
    def prepared(self, observed, bias):
        prior, enabled, support = self.baseline.prepared(observed, bias)
        output = self.baseline(observed, bias, prior, support, **self.baseline_option)
        return output, enabled, support

    def estimate_affine(self, observed, prior, support, blind_reference=None, *, column_gain=None,
                        offset_calibrator=None):
        valid = (observed > 1 / 255) & (observed < 254 / 255)
        gain = self.baseline.native_gain(observed,prior) if column_gain is None else column_gain
        corrected = (observed + .5/255) / gain
        reference = prior.clamp(0, 1)
        residual = corrected - reference
        offset = torch.nanmedian(residual.masked_fill(~valid, float('nan')), dim=-2, keepdim=True).values.nan_to_num()
        evidence = valid.sum(-2, keepdim=True) >= .25 * observed.size(-2)
        active = support & valid & evidence
        if self.blind_scene is not None:
            scene, covered = self.blind_scene(observed) if blind_reference is None else blind_reference
            measured = valid & covered
            alternative = torch.nanmedian((corrected-scene).masked_fill(~measured, float('nan')),
                                          dim=-2, keepdim=True).values.nan_to_num()
            usable = measured.sum(-2, keepdim=True) >= .35 * observed.size(-2)
            difference = (alternative - offset) * usable
            mass = active.sum(-2, keepdim=True) * usable
            frame_level = (difference*mass).sum(-1, keepdim=True) / mass.sum(-1, keepdim=True).clamp_min(1)
            offset = offset + self.cfg['blind_offset_fraction'] * (difference - frame_level) * usable
        elif offset_calibrator is not None or self.offset_model is not None:
            estimator = self.offset_model if offset_calibrator is None else offset_calibrator
            offset = estimator(residual,reference,gain,offset,active)
        return corrected, offset, active

    def forward(self, observed, bias, prior, support, strength, kind='joint_full'):
        if strength == 0:
            return prior
        corrected, offset, active = self.estimate_affine(observed, prior, support)
        cap = self.cfg['cap_dn']/255.
        if kind in ('spectral_full', 'spectral_level', 'spectral_long'):
            valid = (observed > 1 / 255) & (observed < 254 / 255)
            estimate, usable = self.spectral_prior(corrected, prior.clamp(0, 1), valid)
            frame_level = (offset*usable).sum(-1, keepdim=True) / usable.sum(-1, keepdim=True).clamp_min(1)
            update = (estimate + frame_level - offset) * usable
            if kind == 'spectral_long':
                update = long_columns(update)
            offset = offset + update * usable
            kind = 'joint_full' if kind == 'spectral_full' else 'joint_level'
        if kind in ('residual_full', 'residual_level', 'residual_long'):
            valid = (observed > 1/255) & (observed < 254/255)
            base = prior.clamp(0, 1)
            update, usable = self.spectral_residual(corrected, base, valid, offset)
            active = active & usable
            if kind == 'residual_full':
                texture = corrected-base
                level = (texture*active).sum(-2, keepdim=True)/active.sum(-2, keepdim=True).clamp_min(1)
                candidate = base + update + texture - level
            else:
                candidate = base + (long_columns(update) if kind == 'residual_long' else update)
            return project_affine_candidate(candidate, prior, active, strength, cap, 'joint_full')
        return project_affine_candidate(corrected - offset, prior, active,
                                        strength, cap, kind)
