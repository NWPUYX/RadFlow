"""Use one external semantic proposal over a frozen unified result."""

from torch import nn

from .semantic_candidate_risk import select_risk_bounded
from .semantic_disagreement import proposals


METHODS = ("anythermal", "unip_s")


def proposal_fields(baseline, external):
    old, alternative, features = proposals(baseline, external)
    return old, alternative[:, None], (old != alternative)[:, None], features[:, None]


class SemanticExternalProposalRadFlow(nn.Module):
    def __init__(self, base, model, calibration):
        super().__init__()
        self.base = base
        self.references = model
        self.levels = calibration["levels"]
        self.tables = nn.ModuleDict({name: nn.ParameterDict({k: nn.Parameter(v, requires_grad=False)
                                                            for k, v in table.items()})
                                     for name, table in calibration["tables"].items()})

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, baseline = self.base(raw, dataset)
        fields = proposal_fields(baseline, self.references[dataset](corrected))
        result = select_risk_bounded(baseline, *fields, self.tables[dataset], self.levels[dataset],
                                     self.base.limits[dataset])
        return corrected, result
