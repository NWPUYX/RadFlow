"""Calibrate image-level class evidence without changing the radiometric path."""

from math import log

import torch
from torch import nn
from torch.nn import functional as F

from .edge_gradient_radflow import EdgeGradientRadFlow


def presence_features(logits):
    scores = logits[..., ::4, ::4].float().log_softmax(dim=1).flatten(2)
    pixels = scores.shape[-1]
    counts = [max(1, round(pixels * fraction)) for fraction in (.002, .01, .05)]
    top = scores.topk(counts[-1], dim=-1).values
    return torch.stack([*(top[..., :count].mean(-1) for count in counts),
                        scores.logsumexp(-1) - log(pixels)], dim=-1)


class PresenceCalibrator(nn.Module):
    def __init__(self, table):
        super().__init__()
        for field in ("center", "scale", "weight", "intercept", "prior", "supported"):
            self.register_buffer(field, table[field])

    def forward(self, logits):
        features = ((presence_features(logits) - self.center) / self.scale).clamp(-6., 6.)
        evidence = (features * self.weight).sum(-1) + self.intercept
        log_ratio = (F.logsigmoid(evidence) - self.prior.log()).clamp(-1., 1.)
        return log_ratio * self.supported


class SemanticPresenceRadFlow(EdgeGradientRadFlow):
    def __init__(self, base, tables, amount):
        super().__init__(base)
        self.presence = nn.ModuleDict({name: PresenceCalibrator(table) for name, table in tables.items()})
        self.presence_amount = amount

    def forward(self, raw, dataset=None):
        if dataset is None or self.presence_amount == 0:
            return super().forward(raw, dataset)
        corrected, logits = super().forward(raw, dataset)
        unchanged = (corrected == raw).flatten(1).all(1)
        if not unchanged.any():
            return corrected, logits
        output = logits.clone()
        adjust = self.presence[dataset](logits[unchanged])
        output[unchanged] = logits[unchanged] + self.presence_amount * adjust[..., None, None]
        return corrected, output
