"""Admit runner-up proposals that survive reflection in their originating model."""

import torch
from torch import nn

from .semantic_candidate_expansion import candidate_features
from .semantic_candidate_risk import SemanticCandidateRiskRadFlow, select_risk_bounded
from .semantic_disagreement import proposals, scores_from_proposals
from .semantic_paired_reflection import semantic_reflection
from .semantic_reflected_disagreement import reflected_cue


def private_features(primary, native, external, reflected_native, reflected_external):
    native_rank = native.argsort(dim=1, descending=True, stable=True)[:, :3]
    external_rank = external.argsort(dim=1, descending=True, stable=True)[:, :3]
    native_second, external_second = native_rank[:, 1:2], external_rank[:, 1:2]
    incumbent = primary.argmax(1)
    candidates = torch.cat((native_second, external_second), dim=1)
    remains_native = (reflected_native.argsort(dim=1, descending=True, stable=True)[:, :2] == native_second).any(1)
    remains_external = (reflected_external.argsort(dim=1, descending=True, stable=True)[:, :2] == external_second).any(1)
    private_native = (external_rank != native_second).all(1) & remains_native
    private_external = (native_rank != external_second).all(1) & remains_external
    eligible = torch.stack((private_native, private_external), dim=1) & (candidates != incumbent[:, None])

    def margin(logits):
        scores = logits.float()
        return scores.gather(1, candidates) - scores.gather(1, incumbent[:, None])

    a, b = margin(native), margin(external)
    features = torch.stack((a, b, margin(reflected_native) - a, margin(reflected_external) - b), dim=-1)
    return incumbent, candidates, eligible, (features / 4.).tanh()


def private_inputs(control, raw, domain):
    pipe = control.base
    corrected, native = pipe.base(raw, domain)
    teacher = pipe.experts[domain]
    external = teacher(corrected)
    reflected_external = teacher(corrected.flip(-1)).flip(-1)
    reflected_native = semantic_reflection(pipe.base, corrected, domain)
    left, right, initial = proposals(native, external)
    cue_external = reflected_cue(external, reflected_external, left, right)
    cue_native = reflected_cue(native, reflected_native, right, left)
    combined = torch.cat((initial, torch.stack((cue_external, cue_native), dim=-1)), dim=-1)
    before = scores_from_proposals(native, left, right, combined, pipe.tables[domain], pipe.amount[domain])
    fields = candidate_features(before, native, external, reflected_native, reflected_external)
    incumbent = select_risk_bounded(before, *fields, control.tables[domain], control.amounts[domain], control.limits[domain])
    return corrected, incumbent, *private_features(incumbent, native, external, reflected_native, reflected_external)


class SemanticCandidatePrivateRadFlow(nn.Module):
    def __init__(self, base, tables, amounts, limits, calibration):
        super().__init__()
        self.control = SemanticCandidateRiskRadFlow(base, tables, amounts, limits)
        self.levels = calibration["levels"]
        self.readout = nn.ModuleDict({name: nn.ParameterDict({key: nn.Parameter(tensor, requires_grad=False)
                                                              for key, tensor in entries.items()})
                                      for name, entries in calibration["tables"].items()})

    @property
    def candidate(self):
        return self.control.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.control(raw, dataset)
        corrected, primary, *fields = private_inputs(self.control, raw, dataset)
        scores = select_risk_bounded(primary, *fields, self.readout[dataset], self.levels[dataset],
                                     self.control.limits[dataset])
        return corrected, scores
