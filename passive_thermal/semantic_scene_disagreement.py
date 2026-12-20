"""Condition semantic proposal calibration on agreement elsewhere in the same image."""

import torch

from .semantic_disagreement import FEATURES, scores_from_proposals, proposals
from .semantic_domain_disagreement import SemanticDomainDisagreementRadFlow


SCENE_FEATURES = FEATURES + 2
GRID = 4
STRIDE = 8


def scene_proposals(base, reference):
    incumbent, challenger, features = proposals(base, reference)
    batch, classes, height, width = base.shape
    rows = torch.arange(height, device=base.device) * GRID // height
    cols = torch.arange(width, device=base.device) * GRID // width
    block = rows[:, None] * GRID + cols
    sampled_blocks = block[::STRIDE, ::STRIDE]
    low_left = incumbent[:, ::STRIDE, ::STRIDE]
    low_right = challenger[:, ::STRIDE, ::STRIDE]
    agreements = (low_left == low_right).flatten(1).float()
    width_in_table = GRID ** 2 * classes

    def class_blocks(labels, mass):
        columns = (sampled_blocks * classes + labels).flatten(1)
        return mass.new_zeros(batch, width_in_table).scatter_add_(1, columns, mass).view(batch, -1, classes)

    def outside_block(counts):
        return counts.sum(1, keepdim=True) - counts

    shared = outside_block(class_blocks(low_left, agreements))
    cues = []
    for full, small in ((incumbent, low_left), (challenger, low_right)):
        support = outside_block(class_blocks(small, torch.ones_like(agreements)))
        rate = ((shared + 2.) / (support + 4.) - .5).flatten(1)
        coordinates = (block * classes + full).flatten(1)
        cues.append(rate.gather(1, coordinates).view_as(full))
    return incumbent, challenger, torch.cat((features, torch.stack(cues, dim=-1)), dim=-1)


class SemanticSceneDisagreementRadFlow(SemanticDomainDisagreementRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amount[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, original = self.base(raw, dataset)
        incumbent, challenger, features = scene_proposals(original, self.experts[dataset](corrected))
        return corrected, scores_from_proposals(original, incumbent, challenger, features,
                                                self.tables[dataset], self.amount[dataset])
