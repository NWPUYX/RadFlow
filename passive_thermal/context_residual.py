"""Learn complementary detail and level updates under frozen RF14 support."""

import torch
from torch import nn
from torch.nn.functional import avg_pool2d, max_pool2d, pad

from .native_detail import block, vertical_average, zero_level_box
from .observation_reference import resize_like
from .sensor_gradient import gain_confidence_blend, integrate_sensor_gradient, recover_native_affine_detail


def paired_detail_disagreement(first, second, common):
    """Measure counterfactual disagreement after removing column level on common support."""
    delta = (first - second) * 255
    count = common.sum(-2, keepdim=True).clamp_min(1)
    level = (delta * common).sum(-2, keepdim=True) / count
    return ((delta - level).square() * common).sum() / common.sum().clamp_min(1)


class ContextResidual(nn.Module):
    def __init__(self, cfg, baseline, baseline_option, scene_network=None):
        super().__init__()
        self.cfg = cfg
        self.baseline = baseline.eval().requires_grad_(False)
        self.baseline_option = baseline_option
        self.scene_network = scene_network
        self.native_gain = None
        self.gain_aux_detail = None
        if cfg.get('native_gain_calibration'):
            from .native_gain_calibration import NativeGainCalibrator
            self.native_gain = NativeGainCalibrator(cfg.get('gain_width', 48),
                                                   neighbor_evidence=cfg.get('gain_neighbor_evidence', False))
            self.to(cfg['device'])
            return
        if self.scene_network is not None:
            self.to(cfg['device'])
            return
        width = cfg.get('context_width', 24)
        self.stem = nn.Conv2d(12, width, 3, padding=1)
        self.fine = nn.Sequential(block(width), block(width, 2))
        self.mid = nn.Sequential(block(width, 2), block(width))
        self.context_head = None
        if not cfg.get('anchored_detail'):
            self.wide = nn.Sequential(block(width, 2), block(width, 4), block(width))
            self.context_head = nn.Conv2d(2 * width, 1, 3, padding=1)
        self.detail_head = nn.Conv2d(2 * width, 2 if cfg.get('anchored_detail') else 1, 3, padding=1)
        heads = (self.detail_head,) if self.context_head is None else (self.context_head, self.detail_head)
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.to(cfg['device'])

    def train(self, mode=True):
        super().train(mode)
        self.baseline.eval()
        if self.gain_aux_detail is not None:
            self.gain_aux_detail.eval()
        return self

    @torch.no_grad()
    def prepared(self, observed, bias):
        prior, enabled, support = self.baseline.prepared(observed, bias)
        option = self.baseline_option
        output = self.baseline(observed, bias, prior, support, option['strength'], option['kind'])
        return output, enabled, support

    def fields(self, observed, bias, base, support):
        low_clipped = observed <= 1 / 255
        high_clipped = observed >= 254 / 255
        valid = ~(low_clipped | high_clipped)
        vertical_valid = valid[..., 1:, :] & valid[..., :-1, :]
        vertical_raw = pad(observed.diff(dim=-2) * vertical_valid, (0, 0, 1, 0))
        vertical_base = pad(base.diff(dim=-2) * vertical_valid, (0, 0, 1, 0))
        centered_raw = (observed - vertical_average(observed, 11)) * valid
        centered_base = base - vertical_average(base, 11)
        features = (base, observed, bias.clamp(0, 1), (observed - base) * 5, (base - bias) * 5,
                    centered_raw * 5, centered_base * 5, vertical_raw * 8, vertical_base * 8,
                    support, low_clipped, high_clipped)
        fine = self.fine(self.stem(torch.cat(features, dim=1)))
        mid = self.mid(avg_pool2d(fine, 2))
        detail = self.detail_head(torch.cat((fine, resize_like(mid, fine)), dim=1)).tanh()
        if self.context_head is None:
            return None, torch.where(valid, detail[:, :1], detail[:, 1:])
        wide = self.wide(avg_pool2d(mid, 2))
        context = self.context_head(torch.cat((mid, resize_like(wide, mid)), dim=1))
        return resize_like(context.tanh(), base), detail

    def proposal(self, observed, *, clip=True):
        """Estimate the scene before accessing the frozen recovery chain."""
        if self.scene_network is not None:
            output = self.scene_network(observed)
        else:
            context, detail = self.fields(observed, observed, observed, torch.ones_like(observed))
            output = observed + .30 * context + .18 * detail
        return output.clamp(0, 1) if clip else output

    @staticmethod
    def detail_support(observed, support, kind):
        if kind not in ('saturated_only', 'saturated_band', 'interior_only'):
            return support
        clipped = (observed <= 1 / 255) | (observed >= 254 / 255)
        if kind == 'saturated_band':
            clipped = max_pool2d(clipped.to(observed.dtype), (5, 1), stride=1, padding=(2, 0)).bool()
        return support & (~clipped if kind == 'interior_only' else clipped)

    def forward(self, observed, bias, prior, support, strength, kind='learned'):
        if strength == 0:
            return prior
        base = prior.clamp(0, 1)
        cap = self.cfg['cap_dn'] / 255
        if self.native_gain is not None:
            if kind == 'gain_aux_only':
                return self.gain_aux_detail(observed, bias, prior, support, **self.gain_aux_option)
            gain = self.native_gain(observed, prior)
            if kind in ('gain_disjoint', 'gain_and_saturation'):
                saturated = self.detail_support(observed, support, 'saturated_band')
                restore = recover_native_affine_detail(observed, prior, support & ~saturated,
                                                        strength, cap, column_gain=gain)
                if kind == 'gain_disjoint':
                    return restore
                detail = self.gain_aux_detail(observed, bias, prior, support, **self.gain_aux_option)
                return torch.where(saturated, detail, restore)
            if kind in ('gain_frame', 'gain_certified'):
                gain, strength = gain_confidence_blend(observed, prior, support, gain, strength,
                                                       column_guard=kind == 'gain_certified')
                support = support & (strength > 0)
            return recover_native_affine_detail(observed, prior, support, strength, cap, column_gain=gain)
        if kind in ('raw_gradient', 'crossfit_gradient'):
            return integrate_sensor_gradient(observed, prior, support, strength, cap,
                                             crossfit=kind == 'crossfit_gradient')
        if kind in ('native_affine_unit', 'native_affine_crossfit', 'native_affine_consensus'):
            return recover_native_affine_detail(observed, prior, support, strength, cap,
                                                mode=kind.removeprefix('native_affine_'))
        if self.cfg.get('anchored_detail') and self.scene_network is not None:
            active = self.detail_support(observed, support, kind)
            proposal = self.proposal(observed) - base
            correction = zero_level_box(proposal * strength, base, active, cap)
            return torch.where(active, base + correction, prior)
        if self.cfg.get('independent_scene'):
            update = (self.proposal(observed) - base) * strength * support
            if kind == 'learned':
                return torch.where(support, base + update.clamp(-cap, cap), prior)
            level = update.mean(-2, keepdim=True) if kind == 'context_only' else None
            proposal = torch.zeros_like(update) if kind == 'context_only' else update
            correction = zero_level_box(proposal, base, support, cap, target_mean=level)
            return torch.where(support, base + correction, prior)
        context, detail = self.fields(observed, bias, base, support)
        if self.cfg.get('anchored_detail'):
            active = self.detail_support(observed, support, kind)
            correction = zero_level_box(detail * (cap * strength), base, active, cap)
            return torch.where(active, base + correction, prior)
        level = (context * support).mean(-2, keepdim=True) * (cap * strength)
        if kind == 'context_only':
            detail = torch.zeros_like(detail)
        if kind == 'detail_only':
            level = None
        correction = zero_level_box(detail * (cap * strength), base, support, cap, target_mean=level)
        return torch.where(support, base + correction, prior)
