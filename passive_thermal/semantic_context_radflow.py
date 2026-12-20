"""Match semantic inference crops to training while correcting each full native frame."""

from math import ceil

import torch
from torch.nn import functional as F

from .edge_projection_radflow import EdgeProjectionRadFlow


TILE = 512
STRIDE = 256


def starts(length):
    spans = ceil(max(0, length - TILE) / STRIDE)
    return tuple(round((length - TILE) * idx / spans) for idx in range(spans + 1)) if spans else (0,)


def tiled_logits(model, image, dataset):
    height, width = image.shape[-2:]
    padded = F.pad(image, (0, max(0, TILE - width), 0, max(0, TILE - height)), mode="replicate")
    locations = [(y, x) for y in starts(padded.size(-2)) for x in starts(padded.size(-1))]
    feather = torch.hann_window(TILE, periodic=False, device=image.device).clamp_min(.125)
    weight = feather[:, None] * feather[None, :]
    canvas = None
    denominator = image.new_zeros((1, 1, *padded.shape[-2:]))
    crops_per_chunk = max(1, 3 // len(image))
    for first in range(0, len(locations), crops_per_chunk):
        block = locations[first:first + crops_per_chunk]
        stack = torch.cat([padded[..., y:y + TILE, x:x + TILE] for y, x in block])
        values = model.segment(stack, dataset).float().split(len(image))
        if canvas is None:
            canvas = values[0].new_zeros((len(image), values[0].size(1), *padded.shape[-2:]))
        for (y, x), tile in zip(block, values, strict=True):
            canvas[..., y:y + TILE, x:x + TILE] += tile * weight
            denominator[..., y:y + TILE, x:x + TILE] += weight
    return (canvas / denominator)[..., :height, :width]


class SemanticContextRadFlow(EdgeProjectionRadFlow):
    def __init__(self, parent, context_amount):
        super().__init__(parent, parent.edge_amount)
        self.context_amount = context_amount

    def forward(self, raw, dataset=None):
        if dataset is None or self.context_amount == 0:
            return super().forward(raw, dataset)
        corrected = super().forward(raw)
        tiled = tiled_logits(self.candidate, corrected, dataset)
        if self.context_amount == 1:
            return corrected, tiled
        full = self.candidate.segment(corrected, dataset)
        return corrected, torch.lerp(full, tiled, self.context_amount)
