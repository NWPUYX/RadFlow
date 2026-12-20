"""Corroborate scene absence with pre-decoder UNIP-S thermal patch tokens."""

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_cross_expert_evidence import pair_evidence, select_with_response
from .semantic_region_presence import apply_regional_guard, region_slices
from .semantic_scene_presence_detector import DOMAIN, presence_scores, spatial_evidence


FEATURES = 768


def token_regions(tokens):
    regions = []
    for y, x in region_slices(tokens.shape[-2:]):
        part = tokens[..., y, x].float()
        regions.append(torch.cat((part.mean((-2, -1)), part.amax((-2, -1))), dim=-1))
    return torch.stack(regions, dim=1)


def token_logits(tokens, head):
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        return F.linear((tokens - head["mean"]) / head["scale"], head["weight"], head["bias"])


def token_scene_scores(tokens, head):
    return token_logits(tokens, head).amax(dim=1)


def token_inputs(detector, raw):
    control = detector.base
    pipe = control.control.control
    image, primary = pipe.base(raw, DOMAIN)
    source = pipe.references[DOMAIN]
    tokens = source.backbone(image)
    unip = source.decoder([scale(tokens) for scale in source.scales])
    unip = F.interpolate(unip, image.shape[-2:], mode="bilinear", align_corners=False)
    anythermal = pipe.base.base.experts[DOMAIN](image)
    fields = pair_evidence(primary, unip, anythermal)
    logits = select_with_response(primary, *fields, pipe.tables[DOMAIN], pipe.levels[DOMAIN], pipe.base.limits[DOMAIN],
                                  control.weights[DOMAIN], control.strengths[DOMAIN])
    features = torch.cat([spatial_evidence(prediction) for prediction in (primary, unip, anythermal)], dim=-1)
    return image, logits, presence_scores(features, detector.head), token_regions(tokens)


class SemanticRegionTokenPresenceRadFlow(nn.Module):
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
        image, logits, presence, tokens = token_inputs(self.base, raw)
        scores = token_scene_scores(tokens, self.head)
        return image, apply_regional_guard(logits, presence, self.base.thresholds, self.base.active, self.base.strength,
                                           scores, self.thresholds, self.active)
