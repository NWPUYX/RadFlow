"""Bound the score cost of weak class support without deleting confident detections."""

from .semantic_local_presence import local_presence_inputs
from .semantic_presence_support import SemanticPresenceSupportRadFlow


def penalize_weak_support(scores, support, thresholds, level):
    if not level:
        return scores
    cutoff = thresholds * level
    deficit = (cutoff - support).clamp_min(0.) / cutoff.clamp_min(1.e-12)
    deficit.scatter_(1, support.argmax(1, keepdim=True), 0.)
    weak_winner = deficit.gather(1, scores.argmax(1).flatten(1)).reshape(scores.shape[0], 1, *scores.shape[-2:]) > 0
    return scores.float() - weak_winner * deficit[:, :, None, None]


class SemanticPresencePenaltyRadFlow(SemanticPresenceSupportRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, scores, support = local_presence_inputs(self.base, raw, dataset)
        logits = penalize_weak_support(scores, support, self.thresholds[dataset], self.levels[dataset])
        return corrected, logits
