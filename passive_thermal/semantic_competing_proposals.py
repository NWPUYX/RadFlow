"""Compare independently calibrated expert proposals before changing one pixel label."""

import torch
from torch import nn

from .semantic_candidate_outcomes import outcome_logits
from .semantic_candidate_risk import select_risk_bounded
from .semantic_external_proposals import proposal_fields


def candidate_gain(fields, table, amount, limit):
    prior, proposed, different, cues = fields
    probability = outcome_logits(cues, prior[:, None], proposed, table["weight"], table["bias"]).softmax(-1)
    utility = (probability * table["utility"][prior[:, None], proposed]).sum(-1)
    permitted = different & table["supported"][prior[:, None], proposed] & (probability[..., 1] - probability[..., 0] <= limit)
    return (utility - (1. - amount) / 4.).masked_fill(~permitted, -torch.inf)


def competing_output(primary, control, alternative, unip_table, any_table, unip_amount, any_amount, limit):
    if not any_amount:
        return select_risk_bounded(primary, *control, unip_table, unip_amount, limit)
    unip_gain = candidate_gain(control, unip_table, unip_amount, limit)
    any_gain = candidate_gain(alternative, any_table, any_amount, limit)
    take_any = any_gain > unip_gain
    label = torch.where(take_any, alternative[1], control[1])
    accepted = torch.where(take_any, any_gain, unip_gain) > 0
    old_value = primary.float().gather(1, label)
    selected = torch.where(accepted, primary.float().amax(1, keepdim=True) + 1., old_value)
    return primary.float().scatter(1, label, selected)


def competing_inputs(control, raw, name):
    corrected, primary = control.base(raw, name)
    unip = control.references[name](corrected)
    anythermal = control.base.base.experts[name](corrected)
    return corrected, primary, proposal_fields(primary, unip), proposal_fields(primary, anythermal)


class SemanticCompetingProposalsRadFlow(nn.Module):
    def __init__(self, control, calibration):
        super().__init__()
        self.control = control
        self.levels = calibration["levels"]
        self.tables = nn.ModuleDict({name: nn.ParameterDict({k: nn.Parameter(v, requires_grad=False)
                                                            for k, v in table.items()})
                                     for name, table in calibration["tables"].items()})

    @property
    def candidate(self):
        return self.control.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.control(raw, dataset)
        corrected, primary, unip_fields, any_fields = competing_inputs(self.control, raw, dataset)
        result = competing_output(primary, unip_fields, any_fields, self.control.tables[dataset], self.tables[dataset],
                                  self.control.levels[dataset], self.levels[dataset], self.control.base.limits[dataset])
        return corrected, result
