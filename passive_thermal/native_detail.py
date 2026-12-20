"""Restore native spatial detail with the frozen RF13 level and RF11 support."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_mean import independent_sides
from .observation_reference import ObservationReference, column_affine, resize_like


def zero_level_box(proposal, base, support, cap, *, target_mean=None):
    """Project onto the box, allowed pixels and the requested column mean."""
    lower = -torch.minimum(base, torch.full_like(base, cap)) * support
    upper = torch.minimum(1 - base, torch.full_like(base, cap)) * support
    proposed = proposal.clamp(-cap, cap) * support
    if target_mean is None:
        target_sum = torch.zeros_like(base[..., :1, :])
    else:
        target_sum = torch.clamp(target_mean * base.size(-2), min=lower.sum(-2, keepdim=True),
                                 max=upper.sum(-2, keepdim=True))
    with torch.no_grad():
        lo, hi = torch.full_like(base[..., :1, :], -2*cap), torch.full_like(base[..., :1, :], 2*cap)
        for _ in range(16):
            mid = (lo + hi) * .5
            positive = torch.clamp(proposed - mid, min=lower, max=upper).sum(-2, keepdim=True) > target_sum
            lo, hi = torch.where(positive, mid, lo), torch.where(positive, hi, mid)
        trial = proposed - (lo + hi) * .5
        interior = (trial > lower) & (trial < upper)
        boundary = torch.clamp(trial, min=lower, max=upper) * ~interior
    center = ((proposed * interior).sum(-2, keepdim=True) + boundary.sum(-2, keepdim=True) - target_sum)
    center = center / interior.sum(-2, keepdim=True).clamp_min(1)
    return torch.where(interior, torch.clamp(proposed - center, min=lower, max=upper), boundary)


def vertical_average(value, width):
    return F.avg_pool2d(value, (width, 1), stride=1, padding=(width//2, 0), count_include_pad=False)


def block(width, spacing=1):
    return nn.Sequential(nn.Conv2d(width, width, 3, padding=spacing, dilation=spacing, groups=width),
                         nn.Conv2d(width, width, 1), nn.GELU())


def censored_reference(base, raw_ok, radius):
    left_mass, right_mass = independent_sides(raw_ok, radius)
    left, right = independent_sides(base * raw_ok, radius)
    left = left / left_mass.clamp_min(.125)
    right = right / right_mass.clamp_min(.125)
    left_weight = left_mass * torch.exp(-12 * (left-base).abs())
    right_weight = right_mass * torch.exp(-12 * (right-base).abs())
    mass = left_weight + right_weight
    consensus = (left*left_weight + right*right_weight) / mass.clamp_min(1e-5)
    difference = torch.where(mass > .04, consensus - base, 0.)
    return difference, (left-right).abs(), mass.clamp(0, 1.)


class NativeDetail(nn.Module):
    def __init__(self, cfg, rf13, rf11):
        super().__init__()
        self.cfg = cfg
        self.parent = ObservationReference(rf13['config'], rf11, device=cfg['device'])
        self.parent.load_state_dict(rf13['state_dict'], strict=True)
        self.parent.eval().requires_grad_(False)
        self.parent_scales = tuple(rf13['scales'])
        width = cfg['width']
        channels = 13 + 5*bool(cfg.get('physical_inputs')) + 4*bool(cfg.get('censor_inputs'))
        self.input = nn.Conv2d(channels, width, 3, padding=1)
        self.native = nn.Sequential(block(width), block(width, 2), block(width))
        self.context = nn.Sequential(block(width), block(width, 3), block(width, 2))
        self.out = nn.Conv2d(2*width, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.to(cfg['device'])

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @torch.no_grad()
    def prepared(self, observed, bias):
        frozen = self.parent.frozen(observed, bias)
        _, enabled, free, *_ = frozen
        prior = self.parent.apply(observed, bias, frozen, dc_scale=self.parent_scales[0], ac_scale=self.parent_scales[1])
        return prior, enabled, (free > 0) & enabled

    def direction(self, observed, bias, prior, support, *, affine=True):
        base = prior.clamp(0., 1.)
        raw_low, base_low = (vertical_average(value, 11) for value in (observed, base))
        raw_band, base_band = (value - vertical_average(value, 5) for value in (observed, base))
        raw_ok = ((observed > 1/255) & (observed < 254/255)).to(base.dtype)
        interior = (vertical_average(raw_ok, 11) > .97).to(base.dtype)
        gain, _ = column_affine(raw_low, base_low, interior)
        if not affine:
            gain = torch.ones_like(gain)
        raw_detail = ((observed-raw_low)/gain - (base-base_low)) * interior
        native_band = (raw_band/gain - base_band) * interior
        neighbor = F.avg_pool2d(base, (3,7), stride=1, padding=(1,3), count_include_pad=False) - base
        features = (base, observed, bias.clamp(0,1), raw_detail*8, native_band*8, neighbor*5,
                    (base-bias)*8, (observed-base)*5, support, interior,
                    observed <= 1/255, observed >= 254/255, (gain-1).expand_as(base))
        if self.cfg.get('physical_inputs'):
            slabs = zip(raw_low.chunk(2, -2), base_low.chunk(2, -2), interior.chunk(2, -2), strict=True)
            slabs = [column_affine(y, x, usable)[0] for y, x, usable in slabs]
            lower, upper = slabs
            height_low = (base.size(-2)+1)//2
            other = torch.cat((upper.expand(-1,-1,height_low,-1), lower.expand(-1,-1,base.size(-2)-height_low,-1)), -2)
            agreement = (lower-upper).abs().expand_as(base)
            cross_detail = ((observed-raw_low)/other - (base-base_low))*interior
            broad = F.avg_pool2d(base, (3,15), stride=1, padding=(1,7), count_include_pad=False)-base
            features += (cross_detail*8, (other-1)*3, agreement*3, broad*5, broad*(1-raw_ok)*10)
        censor_prior = 0.
        if self.cfg.get('censor_inputs'):
            close, _, close_weight = censored_reference(base, raw_ok, 4)
            wide, disagreement, wide_weight = censored_reference(base, raw_ok, 12)
            missing = 1-raw_ok
            features += (close*missing*10, wide*missing*10, disagreement*4, wide_weight)
            censor_prior = self.cfg.get('censor_prior', 0.) * missing * (close*close_weight + wide*wide_weight)*.5
        features = torch.cat(features, 1)
        native = self.native(self.input(features))
        context = self.context(F.avg_pool2d(native, 2))
        residual = self.out(torch.cat((native, resize_like(context, native)), 1)).tanh()
        prior = self.cfg.get('analytic_prior', 0.) * (raw_detail + native_band)*.5
        return residual * (self.cfg['cap_dn']/255) + prior + censor_prior, raw_detail, native_band

    def forward(self, observed, bias, prior, support, strength, kind='learned'):
        if strength == 0:
            return prior
        base = prior.clamp(0., 1.)
        learned, raw_detail, native_band = self.direction(observed, bias, prior, support, affine=kind != 'unit_gain')
        if kind == 'learned':
            direction = learned
        elif kind == 'single':
            direction = raw_detail
        elif kind in ('analytic', 'unit_gain'):
            direction = (raw_detail + native_band) * .5
        else:
            raise ValueError(f'Unknown source of native detail: {kind}')
        correction = zero_level_box(direction*strength, base, support, self.cfg['cap_dn']/255)
        return torch.where(support, base + correction, prior)
