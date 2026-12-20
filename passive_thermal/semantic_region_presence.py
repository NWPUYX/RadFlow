"""Verify a scene-level absence decision with supervised overlapping thermal regions."""

import torch
from torch import nn

from .semantic_presence_spatial_guard import guarded_inputs
from .semantic_scene_presence_detector import DOMAIN, presence_scores, spatial_evidence


def region_slices(shape):
    height, width = shape
    ph, pw = (5 * height + 7) // 8, (5 * width + 7) // 8
    return tuple((slice(y, y + ph), slice(x, x + pw)) for y in (0, height - ph) for x in (0, width - pw))


def region_evidence(sources):
    boxes = region_slices(sources[0].shape[-2:])
    descriptors = []
    for scores in sources:
        tiles = torch.cat([scores[..., y, x] for y, x in boxes], dim=0)
        values = spatial_evidence(tiles).reshape(len(boxes), len(scores), scores.size(1), -1).transpose(0, 1)
        descriptors.append(values)
    return torch.cat(descriptors, dim=-1)


def region_scores(features, head):
    return presence_scores(features, head).amax(dim=1)


def apply_regional_guard(logits, base_presence, base_limits, base_active, base_strength, regional, limits, active):
    excluded = base_active & (base_presence < base_limits - 2. * (1. - base_strength))
    excluded &= active & (regional < limits)
    excluded &= ~excluded.all(1, keepdim=True)
    scores = logits.float()
    return torch.where(excluded[..., None, None], scores.amin(dim=1, keepdim=True) - 1., scores)


class SemanticRegionPresenceRadFlow(nn.Module):
    def __init__(self, base, calibration):
        super().__init__()
        self.base = base
        self.head = nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in calibration["head"].items()})
        self.register_buffer("thresholds", calibration["thresholds"])
        self.register_buffer("active", calibration["active"])

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset != DOMAIN:
            return self.base(raw, dataset)
        image, logits, presence, sources = guarded_inputs(self.base, raw)
        scores = region_scores(region_evidence(sources), self.head)
        guarded = apply_regional_guard(logits, presence, self.base.thresholds, self.base.active, self.base.strength,
                                       scores, self.thresholds, self.active)
        return image, guarded
