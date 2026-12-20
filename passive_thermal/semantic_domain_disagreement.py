"""Use validation-selected thresholds for the known domain of a semantic head."""

from .semantic_disagreement import SemanticDisagreementRadFlow, proposals, scores_from_proposals


class SemanticDomainDisagreementRadFlow(SemanticDisagreementRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amount[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, original = self.base(raw, dataset)
        incumbent, challenger, features = proposals(original, self.experts[dataset](corrected))
        return corrected, scores_from_proposals(original, incumbent, challenger, features,
                                                self.tables[dataset], self.amount[dataset])
