"""Offset differences from vertical structure, integrated on the open column graph."""

import torch
from torch import nn
from torch.nn import functional as F


def pair_profiles(observed, image, hop, *, raw_structure=False):
    left, right = image[..., :-hop], image[..., hop:]
    diff = right-left
    change = F.pad(diff.diff(dim=-2), (0, 0, 1, 0))
    valid = (observed > 0) & (observed < 1)
    usable = valid[..., :-hop] & valid[..., hop:]
    weight = usable.to(image.dtype)
    intensity = (right+left)*.5
    if raw_structure:
        raw_difference = observed[..., hop:]-observed[..., :-hop]
        raw_change = F.pad(raw_difference.diff(dim=-2), (0,0,1,0))
        adjacent_usable = usable & F.pad(usable[..., :-1,:], (0,0,1,0), value=False)
        intensity = (raw_change-change).abs()*18 * adjacent_usable
    pack = torch.cat((diff*weight*8, diff.abs()*weight*8, change.abs()*weight*18,
                      intensity*weight, weight), dim=1)
    summaries = [block.mean(-2) for block in pack.tensor_split(4, dim=-2)]
    return torch.cat(summaries, dim=1)


def integrate_offsets(unary, edges, steps, anchor, limit):
    """Solve the anchored weighted relative constraints with damped Jacobi."""
    degree = torch.full_like(unary, anchor)
    for hop, _, weight in edges:
        degree = degree + F.pad(weight, (0, hop)) + F.pad(weight, (hop, 0))
    value = torch.clamp(unary, -limit, limit)
    for _ in range(steps):
        rhs = unary*anchor
        for hop, relative, weight in edges:
            rhs = rhs + F.pad(weight*(value[..., hop:]-relative), (0, hop))
            rhs = rhs + F.pad(weight*(value[..., :-hop]+relative), (hop, 0))
        value = torch.clamp(.25*value + .75*(rhs/degree), -limit, limit)
    return value


class RelativeOffsets(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hops = tuple(config['hops'])
        width = config['width']
        self.spatial = None
        features = 20*len(self.hops)+4
        if config.get('spatial_evidence'):
            self.spatial = nn.Sequential(nn.Conv2d(6, 20, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(20, 16, (3,5), padding=(1,2)), nn.GELU())
            features += 32
        self.embed = nn.Sequential(nn.Conv1d(features, width, 5, padding=2), nn.GELU())
        self.context = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, 5, dilation=d, padding=2*d), nn.GELU(),
                          nn.Conv1d(width, width, 1))
            for d in config['dilations']
        )
        self.absolute = nn.Conv1d(width, 1, 1)
        self.coarse = None
        if config.get('coarse_anchor'):
            self.coarse = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                        nn.Conv1d(width, width, 5, dilation=3, padding=6), nn.GELU(),
                                        nn.Conv1d(width, 1, 1))
            nn.init.zeros_(self.coarse[-1].weight)
            nn.init.zeros_(self.coarse[-1].bias)
        self.relative = nn.ModuleList(
            nn.Sequential(nn.Conv1d(2*width+20, width, 1), nn.GELU(), nn.Conv1d(width, 2, 1))
            for _ in self.hops
        )
        for output in (self.absolute, *(branch[-1] for branch in self.relative)):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def forward(self, observed, image, limit):
        profiles = [pair_profiles(observed, image.clamp(0, 1), hop,
                                  raw_structure=self.config.get('raw_structure', False)) for hop in self.hops]
        context = [observed.mean(-2), image.mean(-2), image.std(-2, unbiased=False), (observed-image).mean(-2)*8]
        context.extend(F.pad(profile, (0, hop)) for hop, profile in zip(self.hops, profiles, strict=True))
        if self.spatial is not None:
            difference = observed-image
            dy = F.pad(image.diff(dim=-2), (0,0,1,0))
            features = torch.cat((image.clamp(0,1), observed, difference*5, dy*12,
                                  observed <= 0, observed >= 1), dim=1)
            encoded = self.spatial(F.avg_pool2d(features, (6,1), stride=(6,1)))
            context.extend((encoded.mean(-2), encoded.amax(-2)))
        context = torch.cat(context, 1)
        hidden = self.embed(context)
        for block in self.context:
            hidden = hidden + block(hidden)
        cap = self.config['cap_dn']/255
        unary = self.absolute(hidden)
        if self.coarse is not None:
            length = hidden.shape[-1]
            coarse = self.coarse(F.adaptive_avg_pool1d(hidden, max(1,length//16)))
            unary = unary + F.interpolate(coarse, size=length, mode='linear', align_corners=False)
        unary = cap*unary.tanh()
        edges = []
        confidences = []
        for hop, profile, branch in zip(self.hops, profiles, self.relative, strict=True):
            prediction = branch(torch.cat((hidden[..., :-hop], hidden[..., hop:], profile), 1))
            relative, confidence = prediction[:, :1], prediction[:, 1:]
            available = profile[:, 4::5].mean(1, keepdim=True)
            scale = self.config.get('edge_scale', 1.)
            edges.append((hop, 2*cap*relative.tanh(), confidence.sigmoid()*available*scale))
            confidences.append((confidence, available))
        delta = integrate_offsets(unary, edges, self.config['solve_steps'], self.config['anchor'], limit.squeeze(-2))
        return delta.unsqueeze(-2), edges, confidences

    def relative_loss(self, edges, confidences, target):
        means = target.mean(-2)
        calibration = self.config.get('confidence_weight', 0.)
        losses = []
        for (hop, relative, _), (confidence, visible) in zip(edges, confidences, strict=True):
            true_relative = means[..., hop:]-means[..., :-hop]
            loss = F.smooth_l1_loss(relative, true_relative, beta=.02)
            if calibration:
                supported = ((relative.detach()-true_relative).abs() < 2/255).to(relative.dtype)
                bce = F.binary_cross_entropy_with_logits(confidence, supported, reduction='none')
                loss += calibration * (bce*visible).sum() / visible.sum().clamp_min(1)
            losses.append(loss)
        return torch.stack(losses).mean()
