"""Project semantic logits toward horizontal reflection equivariance after correction."""

import torch
from torch import nn

from .semantic_context_radflow import tiled_logits


def reflection_blend(original, reflected, amount):
    if amount == 0:
        return original
    symmetric = (original.float() + reflected.float()) * .5
    return symmetric if amount == 1 else torch.lerp(original.float(), symmetric, amount)


class SemanticReflectionRadFlow(nn.Module):
    def __init__(self, base, amount):
        super().__init__()
        self.base = base
        self.amount = amount

    @property
    def candidate(self):
        return self.base.candidate

    def paired_logits(self, raw, dataset):
        corrected, original = self.base(raw, dataset)
        mirrored = corrected.flip(-1)
        context = self.base.context_amount
        if context == 0:
            reflected = self.candidate.segment(mirrored, dataset)
        else:
            reflected = tiled_logits(self.candidate, mirrored, dataset)
            if context < 1:
                full = self.candidate.segment(mirrored, dataset)
                reflected = torch.lerp(full, reflected, context)
        return corrected, original, reflected.flip(-1)

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0:
            return self.base(raw, dataset)
        corrected, original, reflected = self.paired_logits(raw, dataset)
        return corrected, reflection_blend(original, reflected, self.amount)
