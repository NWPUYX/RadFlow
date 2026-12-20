"""Keep locally supported labels when a whole-scene detector votes for absence."""

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_cross_expert_evidence import pair_evidence, select_with_response
from .semantic_scene_presence_detector import DOMAIN, presence_scores, spatial_evidence


def guarded_inputs(detector, raw):
    control = detector.base
    pipe = control.control.control
    corrected, primary = pipe.base(raw, DOMAIN)
    unip = pipe.references[DOMAIN](corrected)
    anythermal = pipe.base.base.experts[DOMAIN](corrected)
    fields = pair_evidence(primary, unip, anythermal)
    logits = select_with_response(primary, *fields, pipe.tables[DOMAIN], pipe.levels[DOMAIN], pipe.base.limits[DOMAIN],
                                  control.weights[DOMAIN], control.strengths[DOMAIN])
    sources = (primary, unip, anythermal)
    spatial = torch.cat([spatial_evidence(prediction) for prediction in sources], dim=-1)
    return corrected, logits, presence_scores(spatial, detector.head), sources


def local_votes(sources, window):
    votes = torch.zeros_like(sources[0], dtype=torch.float32)
    for score in sources:
        candidate = score.argmax(dim=1, keepdim=True)
        votes.scatter_add_(1, candidate, torch.full_like(candidate, 1. / len(sources), dtype=torch.float32))
    return F.avg_pool2d(votes, window, stride=1, padding=window // 2, count_include_pad=False)


def guarded_mask(logits, presence, thresholds, enabled, strength, sources, window, minimum_vote):
    suspect = enabled & (presence < thresholds - 2. * (1. - strength))
    removable = suspect[..., None, None] & (local_votes(sources, window) < minimum_vote)
    removable &= ~removable.all(1, keepdim=True)
    scores = logits.float()
    return torch.where(removable, scores.amin(1, keepdim=True) - 1., scores)


class SemanticPresenceSpatialGuardRadFlow(nn.Module):
    def __init__(self, base, guard):
        super().__init__()
        self.base = base
        self.window = guard["window"]
        self.minimum_vote = guard["minimum_vote"]

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset != DOMAIN or not self.base.strength:
            return self.base(raw, dataset)
        image, logits, presence, sources = guarded_inputs(self.base, raw)
        scores = guarded_mask(logits, presence, self.base.thresholds, self.base.active, self.base.strength, sources,
                              self.window, self.minimum_vote)
        return image, scores
