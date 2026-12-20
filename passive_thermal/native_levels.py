"""Guarded native-column level estimation on a frozen spatial restoration."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_mean import independent_sides
from .native_detail import zero_level_box
from .scene_reference import long_columns


class ColumnLevels(nn.Module):
    """Keep native columns and summarize the observation in independent row bands."""

    def __init__(self, cfg, parent, parent_option):
        super().__init__()
        self.cfg = cfg
        self.parent = parent.eval().requires_grad_(False)
        self.parent_option = parent_option
        width = cfg.get('level_width', 56)
        self.row_evidence = nn.Sequential(nn.Conv2d(10, width//2, 3, padding=1), nn.GELU(),
                                          nn.Conv2d(width//2, width//2, 3, padding=1), nn.GELU())
        self.column_input = nn.Conv1d(width, width, 1)
        self.filters = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2*d, dilation=d)
                                     for d in (1, 2, 4, 8, 16, 24))
        self.displacement = nn.Conv1d(width, 1, 3, padding=1)
        nn.init.zeros_(self.displacement.weight)
        nn.init.zeros_(self.displacement.bias)
        self.to(cfg['device'])

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @torch.no_grad()
    def prepared(self, observed, bias):
        original, enabled, support = self.parent.prepared(observed, bias)
        frozen = self.parent(observed, bias, original, support, self.parent_option['strength'], self.parent_option['kind'])
        return frozen, enabled, support

    def profile(self, observed, bias, prior, support, short_scale):
        scene = prior.clamp(0, 1)
        core_signal = observed - observed.mean(-2, keepdim=True)
        valid = ((observed > 1/255) & (observed < 254/255)).to(scene.dtype)
        pooled = lambda value: F.avg_pool2d(value, (12, 1), stride=(12, 1))
        coarse = pooled(scene)
        left, right = independent_sides(coarse, 7)
        observed_vertical = F.pad(observed.diff(dim=-2).abs(), (0,0,1,0))
        corrected_vertical = F.pad(scene.diff(dim=-2).abs(), (0,0,1,0))
        raw = pooled(observed)
        centered_raw = pooled(core_signal)
        correction = pooled((observed-bias)*5)
        residual = pooled((scene-bias)*6)
        if self.cfg.get('invariant_features'):
            def relative(value):
                earlier, later = independent_sides(value, 9)
                return value - (earlier+later)*.5
            bands = ((coarse-(left+right)*.5)*4, relative(raw), relative(centered_raw),
                     relative(correction), relative(residual))
        else:
            bands = (coarse, raw, centered_raw, correction, residual)
        features = torch.cat((*bands, pooled(observed_vertical*10), pooled(corrected_vertical*10),
                              (coarse-left)*4, (coarse-right)*4, pooled((valid+support)*.5)), 1)
        evidence = self.row_evidence(features)
        summary = self.column_input(torch.cat((evidence.mean(-2), evidence.amax(-2)), 1))
        for layer in self.filters:
            summary = summary + .35 * F.gelu(layer(summary))
        step = self.displacement(summary).unsqueeze(-2).tanh() * (self.cfg['level_cap_dn']/255.)
        long = long_columns(step, self.cfg.get('wavelength', 32))
        return long + (step - step.mean(-1, keepdim=True) - long)*short_scale

    def forward(self, observed, bias, prior, support, strength, kind='learned'):
        if strength == 0:
            return prior
        if kind not in ('learned', 'long_only', 'soft_support', 'long_soft'):
            raise ValueError(f'Unknown column-level mode {kind}')
        base = prior.clamp(0,1)
        cap = self.cfg['level_cap_dn']/255.
        only_long = kind in ('long_only', 'long_soft')
        short = 0. if only_long else self.cfg.get('short_level_scale', 1.)
        wanted = self.profile(observed, bias, prior, support, short) * strength
        fraction = support.float().mean(-2, keepdim=True)
        floor = self.cfg.get('min_free', .45)
        if kind in ('soft_support', 'long_soft'):
            quality = ((fraction-floor) / (1-floor)).clamp(0,1)
            smooth = F.avg_pool2d(F.pad(quality, (7,7,0,0), mode='replicate'), (1,15), stride=1)
            wanted = wanted * smooth
            if only_long:
                wanted = long_columns(wanted, self.cfg.get('wavelength',32))
        wanted = wanted * (fraction >= floor)
        # A constant proposal gives the minimum-energy spatial allocation for the requested mean.
        correction = zero_level_box(torch.zeros_like(base), base, support, cap, target_mean=wanted)
        return torch.where(support, base + correction, prior)
