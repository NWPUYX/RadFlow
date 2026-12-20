"""Limit expected pixel-accuracy cost when maximizing candidate IoU utility."""

import torch

from .semantic_candidate_expansion import expansion_inputs
from .semantic_candidate_outcomes import outcome_logits
from .semantic_candidate_utility import SemanticCandidateUtilityRadFlow, select_utility


def select_risk_bounded(primary, incumbent, candidates, shared, features, table, amount, limit):
    if amount == 0. or limit == 1.:
        return select_utility(primary, incumbent, candidates, shared, features, table, amount)
    probs = outcome_logits(features, incumbent[:, None], candidates, table["weight"], table["bias"]).softmax(dim=-1)
    gain = (probs * table["utility"][incumbent[:, None], candidates]).sum(-1)
    permitted = (shared & table["supported"][incumbent[:, None], candidates] &
                 (probs[..., 1] - probs[..., 0] <= limit))
    eligible_gain, position = gain.masked_fill(~permitted, -torch.inf).max(1, keepdim=True)
    chosen = candidates.gather(1, position)
    current = primary.float().gather(1, chosen)
    proposal = torch.where(eligible_gain > (1. - amount) / 4., primary.float().amax(1, keepdim=True) + 1., current)
    return primary.float().scatter(1, chosen, proposal)


class SemanticCandidateRiskRadFlow(SemanticCandidateUtilityRadFlow):
    def __init__(self, base, tables, amounts, limits):
        super().__init__(base, tables, amounts)
        self.limits = limits

    def forward(self, raw, dataset=None):
        if dataset is None or self.amounts[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, primary, *candidates = expansion_inputs(self.base, raw, dataset)
        logits = select_risk_bounded(primary, *candidates, self.tables[dataset], self.amounts[dataset], self.limits[dataset])
        return corrected, logits
