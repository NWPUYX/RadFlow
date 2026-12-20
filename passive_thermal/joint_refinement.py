"""Adapt the proven observation anchor and native detail paths with an immutable guard."""

from copy import deepcopy

import torch
from torch import nn

from .native_detail import zero_level_box
from .scene_reference import long_columns


def project_adaptation(prior, output, support, strength, kind, cap):
    """Retain one radiometric component of the learned update within the guard."""
    base = prior.clamp(0, 1)
    update = (output.clamp(0, 1) - base) * support * strength
    if kind == 'project_ac':
        correction = zero_level_box(update, base, support, cap)
    else:
        level = update.mean(-2, keepdim=True)
        if kind == 'project_long':
            level = long_columns(level)
        correction = zero_level_box(torch.zeros_like(base), base, support, cap, target_mean=level)
    return torch.where(support, base + correction, prior)


class JointRefinement(nn.Module):
    def __init__(self,cfg,baseline,baseline_option):
        super().__init__()
        self.cfg = cfg
        self.baseline = baseline.eval().requires_grad_(False)
        self.option = baseline_option
        self.adapted = deepcopy(baseline)
        self.adapted.parent.anchor.requires_grad_(True)
        if cfg.get('adapt_detail', True):
            self.adapted.out.requires_grad_(True)
            if cfg.get('adapt_native',True):
                self.adapted.native.requires_grad_(True)
                self.adapted.context.requires_grad_(True)
        self.to(cfg['device'])

    def train(self,mode=True):
        super().train(mode)
        self.baseline.eval()
        return self

    @torch.no_grad()
    def prepared(self,observed,bias):
        prior,enabled,support = self.baseline.prepared(observed,bias)
        frozen = self.baseline(observed,bias,prior,support,self.option['strength'],self.option['kind'])
        return frozen,enabled,support

    def paired_scene_loss(self, observed, counterpart, clean):
        """Factor the common clean structure from two independent stripe fields."""
        anchor = self.adapted.parent.anchor
        a, b = anchor(torch.cat((observed, counterpart))).chunk(2)
        target = anchor.pool(clean)
        shared = ((a + b) * .5 - target) * 255
        disagreement = (a - b) * 255
        weights = self.cfg['loss']
        return weights['scene_supervision'] * shared.square().mean() + (
            weights['scene_consistency'] * disagreement.square().mean())

    def forward(self,observed,bias,prior,support,strength,kind='learned'):
        if strength == 0:
            return prior
        anchor = self.baseline.parent if kind=='detail_only' else self.adapted.parent
        keep_detail = kind == 'anchor_only' or not self.cfg.get('adapt_detail', True)
        detail = self.baseline if keep_detail else self.adapted
        inputs = anchor.frozen(observed,bias)
        scales = self.baseline.parent_scales
        proposal = anchor.apply(observed,bias,inputs,dc_scale=scales[0],ac_scale=scales[1])
        output = detail(observed,bias,proposal,support,self.option['strength'],self.option['kind'])
        if kind in ('project_level', 'project_long', 'project_ac'):
            return project_adaptation(prior,output,support,strength,kind,self.cfg['cap_dn']/255.)
        return torch.where(support,torch.lerp(prior,output,strength),prior)
