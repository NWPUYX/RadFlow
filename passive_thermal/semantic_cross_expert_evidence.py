"""Read one expert's signed margin on the exact label pair proposed by another."""

import torch
from torch import nn

from .semantic_external_proposals import proposal_fields
from .semantic_external_reflection import select_reflection as select_with_response


def pair_evidence(primary, proposing, corroborating):
    incumbent, proposal, different, features = proposal_fields(primary, proposing)
    corroborating = corroborating.float()
    margin = corroborating.gather(1, proposal) - corroborating.gather(1, incumbent[:, None])
    return incumbent, proposal, different, features, (margin / 4.).tanh()


def cross_expert_inputs(pipe, raw, name):
    corrected, primary = pipe.base(raw, name)
    proposing = pipe.references[name](corrected)
    corroborating = pipe.base.base.experts[name](corrected)
    return corrected, primary, pair_evidence(primary, proposing, corroborating)


class SemanticCrossExpertEvidenceRadFlow(nn.Module):
    def __init__(self, control, calibration):
        super().__init__()
        self.control = control
        self.strengths = calibration["strengths"]
        self.weights = nn.ParameterDict({k: nn.Parameter(v, requires_grad=False)
                                         for k, v in calibration["weights"].items()})

    @property
    def candidate(self):
        return self.control.candidate

    def forward(self, raw, dataset=None):
        if not self.strengths.get(dataset, 0.):
            return self.control(raw, dataset)
        pipe = self.control.control
        corrected, primary, fields = cross_expert_inputs(pipe, raw, dataset)
        prediction = select_with_response(primary, *fields, pipe.tables[dataset], pipe.levels[dataset],
                                          pipe.base.limits[dataset], self.weights[dataset], self.strengths[dataset])
        return corrected, prediction
