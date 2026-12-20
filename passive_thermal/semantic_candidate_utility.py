"""Price candidate repair, harm, and other errors by their marginal IoU change."""

import torch

from .semantic_candidate_expansion import SemanticCandidateExpansionRadFlow, expansion_inputs
from .semantic_candidate_outcomes import outcome_logits


def iou_utility(confusion, floor_fraction):
    if not 0. <= floor_fraction < 1.:
        raise ValueError("The union floor must be a fraction of the annotated calibration pixels.")
    matrix = confusion.double()
    intersection = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    union = union.clamp_min((matrix.sum() * floor_fraction).clamp_min(2.))
    hit = union.reciprocal()
    removed = intersection / (union * (union - 1.))
    added = intersection / (union * (union + 1.))
    repair = removed[:, None] + hit[None, :]
    harm = hit[:, None] + added[None, :]
    neither = removed[:, None] - added[None, :]
    utilities = torch.stack((repair, -harm, neither), dim=-1)
    return (utilities / torch.maximum(repair, harm)[..., None]).float()


def select_utility(primary, incumbent, candidates, shared, features, table, amount):
    if amount == 0.:
        return primary
    prediction = outcome_logits(features, incumbent[:, None], candidates, table["weight"], table["bias"]).softmax(dim=-1)
    utility = table["utility"][incumbent[:, None], candidates]
    expected = (prediction * utility).sum(dim=-1)
    allowed = shared & table["supported"][incumbent[:, None], candidates]
    gain, position = expected.masked_fill(~allowed, -torch.inf).max(1, keepdim=True)
    chosen = candidates.gather(1, position)
    current = primary.float().gather(1, chosen)
    next_value = torch.where(gain > (1. - amount) / 4., primary.float().amax(1, keepdim=True) + 1., current)
    return primary.float().scatter(1, chosen, next_value)


class SemanticCandidateUtilityRadFlow(SemanticCandidateExpansionRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amounts[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, primary, *candidates = expansion_inputs(self.base, raw, dataset)
        return corrected, select_utility(primary, *candidates, self.tables[dataset], self.amounts[dataset])
