"""Compare both proposals under the same reflection of the corrected scene."""

from types import SimpleNamespace

import torch

from .semantic_disagreement import scores_from_proposals
from .semantic_domain_disagreement import SemanticDomainDisagreementRadFlow
from .semantic_rank_radflow import rerank
from .semantic_reflected_disagreement import REFLECTED_FEATURES, reflected_cue, reflected_proposals
from .semantic_scene_rank import scene_rank_views


PAIRED_FEATURES = REFLECTED_FEATURES + 1


class CorrectedScene(SimpleNamespace):
    def __call__(self, image):
        return image


def semantic_reflection(ranker, corrected, dataset):
    flipped = corrected.flip(-1)
    frozen = CorrectedScene(candidate=ranker.base.candidate, context_amount=ranker.base.context_amount)
    _, logits, ids, scores, features = scene_rank_views(frozen, flipped, dataset)
    return rerank(logits, ids, scores, features, ranker.tables[dataset], ranker.amount).flip(-1)


def paired_proposals(expert, corrected, initial, ranker, dataset):
    incumbent, challenger, features = reflected_proposals(expert, corrected, initial)
    aligned = semantic_reflection(ranker, corrected, dataset)
    cue = reflected_cue(initial, aligned, challenger, incumbent)
    return incumbent, challenger, torch.cat((features, cue.unsqueeze(-1)), dim=-1)


class SemanticPairedReflectionRadFlow(SemanticDomainDisagreementRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amount[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, original = self.base(raw, dataset)
        incumbent, challenger, features = paired_proposals(self.experts[dataset], corrected, original, self.base, dataset)
        return corrected, scores_from_proposals(original, incumbent, challenger, features,
                                                self.tables[dataset], self.amount[dataset])
