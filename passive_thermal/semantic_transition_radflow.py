"""Reject unsupported label swaps proposed by a frozen candidate ranker."""

import torch
from torch import nn

from .semantic_rank_radflow import context_views, rank_features, rerank


def ranking_views(ranker, raw, dataset):
    corrected, fused, native, tiled = context_views(ranker.base, raw, dataset)
    ids, scores, features = rank_features(fused, native, tiled)
    return corrected, fused, rerank(fused, ids, scores, features, ranker.tables[dataset], ranker.amount)


def retain_supported(original, proposed, table):
    previous, updated = original.argmax(dim=1), proposed.argmax(dim=1)
    accepted = table[previous, updated]
    return torch.where(accepted[:, None], proposed, original)


class SemanticTransitionRadFlow(nn.Module):
    def __init__(self, base, tables):
        super().__init__()
        self.base = base
        self.tables = nn.ParameterDict({name: nn.Parameter(value, requires_grad=False) for name, value in tables.items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None:
            return self.base(raw)
        corrected, original, proposed = ranking_views(self.base, raw, dataset)
        return corrected, retain_supported(original, proposed, self.tables[dataset])
