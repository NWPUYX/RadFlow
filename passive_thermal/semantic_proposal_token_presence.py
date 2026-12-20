"""Compare each candidate's thermal tokens with its same-image surroundings."""

import torch
from torch.nn import functional as F

from .semantic_presence_spatial_guard import guarded_inputs
from .semantic_pretrained_token_presence import SemanticPretrainedTokenPresenceRadFlow
from .semantic_region_presence import apply_regional_guard, region_slices
from .semantic_scene_presence_detector import DOMAIN, presence_scores


def proposal_region_features(tokens, logits):
    batch, _, height, width = logits.shape
    classes = logits.size(1)
    labels = logits.argmax(1, keepdim=True)
    membership = torch.zeros((batch, classes, height, width), device=logits.device, dtype=torch.float32)
    membership.scatter_(1, labels, 1.)
    membership = F.adaptive_avg_pool2d(membership, tokens.shape[-2:])
    features = []
    for y, x in region_slices(tokens.shape[-2:]):
        local = tokens[..., y, x].float().flatten(2).transpose(1, 2)
        foreground = membership[..., y, x].flatten(2)
        count = foreground.sum(-1, keepdim=True)
        # A fully occupied or empty region has no within-region contrast.
        with torch.autocast(device_type=local.device.type, enabled=False):
            total = foreground @ local
        average = local.mean(1, keepdim=True)
        inside = torch.where(count > 0., total / count.clamp_min(1.e-6), average)
        complement = local.size(1) - count
        outside = (local.sum(1, keepdim=True) - total) / complement.clamp_min(1.e-6)
        contrast = torch.where((count > 0.) & (complement > 0.), inside - outside, 0.)
        features.append(torch.cat((inside, contrast), dim=-1))
    return torch.stack(features, dim=1)


def proposal_inputs(detector, raw, encoder):
    image, logits, presence, _ = guarded_inputs(detector, raw)
    return image, logits, presence, proposal_region_features(encoder(image), logits)


def proposal_scene_scores(features, head):
    return presence_scores(features, head).amax(dim=1)


class SemanticProposalTokenPresenceRadFlow(SemanticPretrainedTokenPresenceRadFlow):
    def forward(self, raw, dataset=None):
        if dataset != DOMAIN:
            return self.base(raw, dataset)
        image, logits, presence, evidence = proposal_inputs(self.base, raw, self.encoder)
        score = proposal_scene_scores(evidence, self.head)
        return image, apply_regional_guard(logits, presence, self.base.thresholds, self.base.active, self.base.strength,
                                           score, self.thresholds, self.active)
