"""Use peak coherent class evidence to avoid penalizing small objects for their area."""

import torch
from torch.nn import functional as F

from .semantic_candidate_risk import select_risk_bounded
from .semantic_external_proposals import proposal_fields
from .semantic_presence_support import SemanticPresenceSupportRadFlow, apply_presence


def local_label_support(scores):
    top = scores.float().topk(2, dim=1)
    confidence = (top.values[:, :1] - top.values[:, 1:2]).clamp(0., 4.) / 4.
    evidence = confidence.new_zeros(scores.shape).scatter_(1, top.indices[:, :1], confidence)
    local = F.avg_pool2d(evidence, kernel_size=5, stride=1, padding=2, count_include_pad=False)
    return local.amax(dim=(-2, -1))


def local_presence_inputs(control, raw, domain):
    corrected, base = control.base(raw, domain)
    external = control.references[domain](corrected)
    fields = proposal_fields(base, external)
    scores = select_risk_bounded(base, *fields, control.tables[domain], control.levels[domain], control.base.limits[domain])
    support = torch.maximum(local_label_support(base), local_label_support(external))
    return corrected, scores, support


class SemanticLocalPresenceRadFlow(SemanticPresenceSupportRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, scores, support = local_presence_inputs(self.base, raw, dataset)
        return corrected, apply_presence(scores, support, self.thresholds[dataset], self.levels[dataset])
