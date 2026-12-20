"""Use a pre-fusion scale for candidate prototype evidence."""

import torch

from .native_thermal_alignment import native_student_features
from .semantic_context_radflow import tiled_logits
from .semantic_prototype_rank import SemanticPrototypeRankRadFlow, blend_scores, prototype_delta
from .semantic_rank_radflow import boost, rank_features


def intermediate_views(ranker, raw, dataset, evidence_stage):
    base = ranker.base
    corrected = base(raw)
    tiled = tiled_logits(base.candidate, corrected, dataset)
    native, features = native_student_features(base.candidate, corrected, dataset, evidence_stage=evidence_stage)
    return corrected, torch.lerp(native, tiled, base.context_amount), native, tiled, features


class SemanticIntermediateRankRadFlow(SemanticPrototypeRankRadFlow):
    def __init__(self, ranker, tables, amount, evidence_stage):
        super().__init__(ranker, tables, amount)
        self.evidence_stage = evidence_stage

    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0.:
            return self.base(raw, dataset)
        corrected, fused, native, tiled, feature = intermediate_views(self.base, raw, dataset, self.evidence_stage)
        ids, scores, cues = rank_features(fused, native, tiled)
        previous = boost(self.base.tables[dataset], ids, cues, 1)
        evidence = prototype_delta(feature, self.centers[dataset], ids, self.supported[dataset], previous)
        return corrected, blend_scores(fused, ids, scores, previous, evidence, self.base.amount, self.amount)
