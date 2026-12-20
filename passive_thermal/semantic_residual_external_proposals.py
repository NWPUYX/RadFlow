"""Calibrate AnyThermal label proposals against the actual RF135 output."""

from torch import nn

from .semantic_candidate_risk import select_risk_bounded
from .semantic_cross_expert_evidence import pair_evidence, select_with_response
from .semantic_external_proposals import proposal_fields


DOMAIN = "fmb"


def residual_inputs(model, raw):
    pipe = model.control.control
    corrected, primary = pipe.base(raw, DOMAIN)
    unip = pipe.references[DOMAIN](corrected)
    anythermal = pipe.base.base.experts[DOMAIN](corrected)
    fields = pair_evidence(primary, unip, anythermal)
    old = select_with_response(primary, *fields, pipe.tables[DOMAIN], pipe.levels[DOMAIN], pipe.base.limits[DOMAIN],
                               model.weights[DOMAIN], model.strengths[DOMAIN])
    return corrected, old, proposal_fields(old, anythermal)


class SemanticResidualExternalProposalRadFlow(nn.Module):
    def __init__(self, base, calibration):
        super().__init__()
        self.base = base
        self.level = calibration["level"]
        self.table = nn.ParameterDict({key: nn.Parameter(value, requires_grad=False) for key, value in calibration["table"].items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset != DOMAIN or not self.level:
            return self.base(raw, dataset)
        image, incumbent, proposals = residual_inputs(self.base, raw)
        scores = select_risk_bounded(incumbent, *proposals, self.table, self.level, self.base.control.control.base.limits[DOMAIN])
        return image, scores
