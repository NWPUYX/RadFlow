"""Admit shared nonwinner proposals using both models' original and reflected evidence."""

import torch
from torch import nn

from .semantic_disagreement import proposals, scores_from_proposals
from .semantic_paired_reflection import semantic_reflection
from .semantic_reflected_disagreement import reflected_cue


FEATURES = 4


def candidate_features(primary, native, external, reflected_native, reflected_external):
    incumbent = primary.argmax(1)
    candidates = native.argsort(dim=1, descending=True, stable=True)[:, :3]
    teacher = external.argsort(dim=1, descending=True, stable=True)[:, :3]
    shared = ((candidates[:, :, None] == teacher[:, None]).any(2)
              & (candidates != candidates[:, :1]) & (candidates != teacher[:, :1]))

    def margins(logits):
        logits = logits.float()
        return logits.gather(1, candidates) - logits.gather(1, incumbent[:, None])

    old_native, old_external = margins(native), margins(external)
    extra = torch.stack((old_native, old_external, margins(reflected_native) - old_native,
                         margins(reflected_external) - old_external), dim=-1)
    return incumbent, candidates, shared, (extra / 4.).tanh()


def expansion_inputs(pipe, raw, dataset):
    corrected, native = pipe.base(raw, dataset)
    teacher = pipe.experts[dataset]
    external = teacher(corrected)
    reflected_external = teacher(corrected.flip(-1)).flip(-1)
    reflected_native = semantic_reflection(pipe.base, corrected, dataset)
    left, right, basic = proposals(native, external)
    cue_external = reflected_cue(external, reflected_external, left, right)
    cue_native = reflected_cue(native, reflected_native, right, left)
    evidence = torch.cat((basic, torch.stack((cue_external, cue_native), dim=-1)), dim=-1)
    primary = scores_from_proposals(native, left, right, evidence, pipe.tables[dataset], pipe.amount[dataset])
    return corrected, primary, *candidate_features(primary, native, external, reflected_native, reflected_external)


def select_expanded(primary, incumbent, candidates, shared, features, table, amount):
    if amount == 0.:
        return primary
    odds = (features * table["weight"]).sum(dim=-1) + table["bias"][incumbent[:, None], candidates]
    allowed = shared & table["supported"][incumbent[:, None], candidates]
    odds, position = odds.masked_fill(~allowed, -torch.inf).max(1, keepdim=True)
    chosen = candidates.gather(1, position)
    original = primary.float().gather(1, chosen)
    changed = torch.where(odds > 2. * (1. - amount), primary.float().amax(1, keepdim=True) + 1., original)
    return primary.float().scatter(1, chosen, changed)


class SemanticCandidateExpansionRadFlow(nn.Module):
    def __init__(self, base, tables, amounts):
        super().__init__()
        self.base = base
        self.tables = nn.ModuleDict({name: nn.ParameterDict({
            k: nn.Parameter(v, requires_grad=False) for k, v in table.items()}) for name, table in tables.items()})
        self.amounts = amounts

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or self.amounts[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, primary, incumbent, candidates, shared, features = expansion_inputs(self.base, raw, dataset)
        return corrected, select_expanded(primary, incumbent, candidates, shared, features,
                                          self.tables[dataset], self.amounts[dataset])
