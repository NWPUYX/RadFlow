"""Evaluate a denser native semantic pass after the unchanged correction."""

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_context_radflow import tiled_logits


class SemanticZoomRadFlow(nn.Module):
    def __init__(self, base, scale, amount):
        super().__init__()
        self.base = base
        self.scale = scale
        self.amount = amount

    @property
    def candidate(self):
        return self.base.candidate

    def views(self, raw, dataset):
        corrected = self.base(raw)
        context = self.base.context_amount
        crops = tiled_logits(self.candidate, corrected, dataset) if context else None
        native = self.candidate.segment(corrected, dataset)
        shape = corrected.shape[-2:]
        enlarged_size = tuple(round(self.scale * side) for side in shape)
        enlarged = F.interpolate(corrected, size=enlarged_size, mode="bilinear", align_corners=False)
        detail = self.candidate.segment(enlarged, dataset)
        detail = F.interpolate(detail, size=shape, mode="bilinear", align_corners=False, antialias=True)
        return corrected, native, detail, crops

    def blend(self, native, detail, crops, amount):
        score = native if amount == 0 else torch.lerp(native, detail, amount)
        return score if crops is None else torch.lerp(score, crops, self.base.context_amount)

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0:
            return self.base(raw, dataset)
        corrected, native, detail, crops = self.views(raw, dataset)
        return corrected, self.blend(native, detail, crops, self.amount)
