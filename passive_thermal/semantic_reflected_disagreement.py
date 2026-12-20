"""Use an aligned reflection to measure independent proposal stability."""

import torch

from .semantic_disagreement import FEATURES, proposals, scores_from_proposals
from .semantic_domain_disagreement import SemanticDomainDisagreementRadFlow


REFLECTED_FEATURES = FEATURES + 1


def reflected_cue(original, aligned, incumbent, challenger):
    def margin(logits):
        logits = logits.float()
        return (logits.gather(1, challenger[:, None]) - logits.gather(1, incumbent[:, None])).squeeze(1)

    return ((margin(aligned) - margin(original)) / 4.).tanh()


def reflected_proposals(expert, corrected, initial):
    original = expert(corrected)
    incumbent, challenger, features = proposals(initial, original)
    aligned = expert(corrected.flip(-1)).flip(-1)
    cue = reflected_cue(original, aligned, incumbent, challenger)
    return incumbent, challenger, torch.cat((features, cue.unsqueeze(-1)), dim=-1)


class SemanticReflectedDisagreementRadFlow(SemanticDomainDisagreementRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amount[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, original = self.base(raw, dataset)
        incumbent, challenger, features = reflected_proposals(self.experts[dataset], corrected, original)
        return corrected, scores_from_proposals(original, incumbent, challenger, features,
                                                self.tables[dataset], self.amount[dataset])
