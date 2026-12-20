"""Frozen RF11 with a bounded, two-dimensional coarse scene reference."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_mean import make_column_model, restore_mean
from .gain_eval import reference_masks


def long_columns(profile, wavelength=32):
    """Project column means onto nonconstant horizontal modes of the given scale."""
    width = profile.size(-1)
    frequency = torch.arange(width // 2 + 1, device=profile.device)
    band = (frequency > 0) & (frequency <= width // wavelength)
    return torch.fft.irfft(torch.fft.rfft(profile) * band, n=width)


def split_supported(field, free, *, wavelength, dc_cap, ac_cap, min_free, ac_field=None):
    """Protect fixed pixels and allocate independent DC and column-centered updates."""
    fraction = free.mean(-2, keepdim=True)
    valid = fraction >= min_free
    safe_fraction = fraction.clamp_min(min_free)
    ac_field = field if ac_field is None else ac_field
    field_mean = (ac_field * free).mean(-2, keepdim=True) / safe_fraction
    dc = long_columns(field.mean(-2, keepdim=True), wavelength)
    dc = torch.clamp(dc, -dc_cap * fraction, dc_cap * fraction) * valid
    centered = (ac_field - field_mean) * free * valid
    scale = (ac_cap / centered.abs().amax(-2, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    return free * (dc / safe_fraction), centered * scale


def coarse_block(width, dilation):
    return nn.Sequential(nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation), nn.GELU(),
                         nn.Conv2d(width, width, 3, padding=1), nn.GELU())


class FrozenSceneRefinement(nn.Module):
    def __init__(self, cfg, parent_state, *, device):
        super().__init__()
        self.cfg = cfg
        self.parent = make_column_model(parent_state['config']).to(device).eval().requires_grad_(False)
        self.parent.load_state_dict(parent_state['weights'], strict=True)

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @torch.no_grad()
    def frozen(self, observed, bias):
        support_data = []

        def proposal(view, base):
            candidate, level, _, support, displacement = self.parent.estimate_with_support(view, base)
            support_data.append((support, displacement))
            return candidate, level

        if self.parent.cfg.get('views', 1) != 1 or self.parent.cfg.get('intensity_view'):
            raise ValueError('RF12 support replay requires the locked single-view RF11 wrapper')
        prior, enabled, _ = restore_mean(self.parent, observed, bias, proposal=proposal)
        edge_dn = self.parent.cfg['graph_refine']['edge_dn']
        protected = reference_masks(prior.clamp(0, 1), edge_threshold_dn=edge_dn)['vertical_edge']
        support, displacement = support_data[0]
        extra = (displacement,) if any(self.cfg.get(key) for key in
                                       ('reallocate_gain', 'static_reallocation', 'redistribution_strength')) else ()
        return prior, enabled, support * ~protected, *extra

    def apply(self, observed, bias, parent, *, dc_scale=1., ac_scale=1.):
        prior, enabled, free, *extra = parent
        if dc_scale == 0. and ac_scale == 0.:
            return prior
        dc, ac = self.proposal(observed, bias, prior, free, *extra)
        return torch.where(enabled & (free > 0), prior + dc_scale * dc + ac_scale * ac, prior)


class SceneReference(FrozenSceneRefinement):
    def __init__(self, cfg, parent_state, *, device):
        super().__init__(cfg, parent_state, device=device)
        width = cfg['width']
        self.input = nn.Conv2d(9 + int(bool(cfg.get('reallocate_gain'))), width, 3, padding=1)
        self.local = coarse_block(width, 1)
        self.context = coarse_block(width, 2)
        channels = (1 + int(bool(cfg.get('independent_fields'))) + int(bool(cfg.get('detail_gain')))
                    + int(bool(cfg.get('censor_gain'))) + int(bool(cfg.get('reallocate_gain'))))
        self.output = nn.Conv2d(width * 2, channels, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.to(device)

    def proposal(self, observed, bias, prior, free, displacement=None):
        result = self.propose_once(observed, bias, prior, free, displacement)
        if not self.training and self.cfg.get('reflect'):
            arguments = (observed, bias, prior, free, displacement)
            mirrored = self.propose_once(*(value.flip((-1,)) if value is not None else None for value in arguments))
            return tuple((current + opposite.flip((-1,))) * .5
                         for current, opposite in zip(result, mirrored, strict=True))
        return result

    def propose_once(self, observed, bias, prior, free, displacement=None):
        cfg = self.cfg
        center = observed - observed.mean(-2, keepdim=True)
        correction = (prior - bias) * 8
        scene = prior.clamp(0, 1)
        vertical = F.pad(observed.diff(dim=-2), (0, 0, 1, 0))
        features = (scene, bias.clamp(0, 1), observed, center * 2, correction,
                    vertical.abs() * 10, free, (observed <= 0), (observed >= 1))
        if cfg.get('reallocate_gain'):
            features += (8 * displacement,)
        features = torch.cat(features, 1)
        pooled = F.avg_pool2d(features, cfg['stride'], stride=cfg['stride'])
        local = self.local(self.input(pooled))
        wide = self.context(F.avg_pool2d(local, 2, stride=2))
        wide = F.interpolate(wide, size=local.shape[-2:], mode='bilinear', align_corners=False)
        estimate = self.output(torch.cat((local, wide), 1))
        estimate = F.interpolate(estimate, size=prior.shape[-2:], mode='bilinear', align_corners=False)
        fields = estimate.tanh() * (cfg['field_cap_dn'] / 255.)
        dc_field = fields[:, :1]
        ac_field = fields[:, 1:2] if cfg.get('independent_fields') else dc_field
        auxiliary = 1 + int(bool(cfg.get('independent_fields')))
        if cfg.get('detail_gain'):
            coarse_scene = F.avg_pool2d(scene, cfg['stride'], stride=cfg['stride'])
            detail = scene - F.interpolate(coarse_scene, size=scene.shape[-2:], mode='bilinear', align_corners=False)
            ac_field = ac_field + estimate[:, auxiliary:auxiliary+1].tanh() * cfg['detail_gain'] * detail
            auxiliary += 1
        if cfg.get('censor_gain'):
            neighbors = F.avg_pool2d(F.pad(scene, (4, 4, 1, 1), mode='reflect'), (3, 9), stride=1)
            direction = (neighbors - scene).clamp(-.12, .12) * ((observed <= 0) | (observed >= 1))
            ac_field = ac_field + estimate[:, auxiliary:auxiliary+1].tanh() * cfg['censor_gain'] * direction
            auxiliary += 1
        if cfg.get('reallocate_gain') or cfg.get('static_reallocation'):
            usable = (free > 0).to(free.dtype)
            applied = usable * displacement
            uniform = usable * applied.mean(-2, keepdim=True) / usable.mean(-2, keepdim=True).clamp_min(.25)
            direction = uniform - applied
            amount = cfg.get('static_reallocation', 0.)
            if cfg.get('reallocate_gain'):
                amount = amount + estimate[:, auxiliary:auxiliary+1].tanh() * cfg['reallocate_gain']
            ac_field = ac_field + amount * direction
        power = cfg.get('support_power', 1.)
        if power != 1.:
            free = torch.where(free > 0, free.pow(power), 0.)
        return split_supported(dc_field, free,
                               wavelength=cfg['wavelength'], dc_cap=cfg['dc_cap_dn'] / 255.,
                               ac_cap=cfg['ac_cap_dn'] / 255., min_free=cfg['min_free'], ac_field=ac_field)

