"""Read prototype evidence orthogonal to the frozen head's class contrasts."""

import torch
from torch import nn

from .semantic_prototype_rank import SemanticPrototypeRankRadFlow, blend_scores, prototype_delta, prototype_views
from .semantic_rank_radflow import boost, rank_features


def head_basis(head):
    weights = head.weight.detach().flatten(1).cpu().double()
    contrast = weights - weights.mean(0)
    _, singular, axes = torch.linalg.svd(contrast, full_matrices=False)
    return axes[singular > 1e-9 * singular.max()].float()


def orthogonal_features(dense, basis):
    if basis.size(0) == 0:
        return dense.float()
    axes = basis.double()
    vectors = dense.double().flatten(2)
    removed = axes.T @ (axes @ vectors)
    return (vectors - removed).reshape_as(dense).float()


class SemanticNullspaceRankRadFlow(SemanticPrototypeRankRadFlow):
    def __init__(self, ranker, tables, amount):
        super().__init__(ranker, tables, amount)
        self.bases = nn.ParameterDict({name: nn.Parameter(row["basis"], requires_grad=False)
                                       for name, row in tables.items()})

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0.:
            return self.base(raw, dataset)
        corrected, fused, native, tiled, dense = prototype_views(self.base, raw, dataset)
        ids, scores, features = rank_features(fused, native, tiled)
        previous = boost(self.base.tables[dataset], ids, features, 1)
        residual = orthogonal_features(dense, self.bases[dataset])
        evidence = prototype_delta(residual, self.centers[dataset], ids, self.supported[dataset], previous)
        return corrected, blend_scores(fused, ids, scores, previous, evidence, self.base.amount, self.amount)
