"""Resolve isolated low-margin classes with symmetric thermal-neighbor evidence."""

import torch
from torch import nn
from torch.nn import functional as F


BOOST = .75
NEIGHBOR_MARGIN = .75
THERMAL_DISTANCE = 6. / 255.
PAIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def neighbor_evidence(corrected, scores):
    values, indices = scores.float().topk(2, dim=1)
    winner, alternative = indices.split(1, dim=1)
    gap = values[:, :1] - values[:, 1:]
    padded_labels = F.pad(winner, (1, 1, 1, 1), value=-1)
    padded_gap = F.pad(gap, (1, 1, 1, 1))
    padded_image = F.pad(corrected, (1, 1, 1, 1))
    height, width = corrected.shape[-2:]
    own = torch.zeros_like(winner)
    symmetric = torch.zeros_like(winner)
    for dy, dx in PAIRS:
        matched = []
        for sign in (-1, 1):
            y, x = 1 + sign * dy, 1 + sign * dx
            window = (..., slice(y, y + height), slice(x, x + width))
            neighbor = padded_labels[window]
            own += neighbor == winner
            close = (corrected - padded_image[window]).abs() <= THERMAL_DISTANCE
            matched.append((neighbor == alternative) & (padded_gap[window] >= NEIGHBOR_MARGIN) & close)
        symmetric += matched[0] & matched[1]
    eligible = (own <= 1) & (symmetric >= 2) & (gap < BOOST)
    return alternative, eligible


def apply_neighbor_evidence(scores, alternative, eligible, amount):
    if amount == 0:
        return scores
    return scores.float().scatter_add(1, alternative, eligible.float() * (BOOST * amount))


class SemanticNeighborRadFlow(nn.Module):
    def __init__(self, base, amount):
        super().__init__()
        self.base = base
        self.amount = amount

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        output = self.base(raw, dataset)
        if dataset is None or self.amount == 0:
            return output
        corrected, scores = output
        alternate, supported = neighbor_evidence(corrected, scores)
        return corrected, apply_neighbor_evidence(scores, alternate, supported, self.amount)
