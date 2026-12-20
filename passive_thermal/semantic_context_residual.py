"""Expose spatial evidence in a frozen thermal encoder to a small semantic residual."""

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("shifted", "aligned")
EVIDENCE_STAGE = 2


def feature_width(model):
    return model.backbone.projections[EVIDENCE_STAGE].in_channels


@torch.no_grad()
def thermal_context(model, corrected):
    context = (corrected.float() - .5) / .25
    for stage in model.backbone.stages[:EVIDENCE_STAGE + 1]:
        context = stage(context)
    return context


def spatial_view(features, mode):
    if mode == "aligned":
        return features
    h, w = features.shape[-2:]
    return torch.roll(features, shifts=(h // 2, w // 2), dims=(-2, -1))


class ContextResidual(nn.Module):
    def __init__(self, width, class_counts):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, 48, 1), nn.GroupNorm(6, 48), nn.SiLU(),
                                    nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(6, 48), nn.SiLU())
        self.heads = nn.ModuleDict({name: nn.Conv2d(48, classes, 1) for name, classes in class_counts.items()})
        for head in self.heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, context, domain, mode, shape):
        scores = self.heads[domain](self.layers(spatial_view(context, mode)))
        return 2. * F.interpolate(scores.float(), size=shape, mode="bilinear", align_corners=False).tanh()


class SemanticContextResidualRadFlow(nn.Module):
    def __init__(self, base, counts, setup):
        super().__init__()
        self.base = base
        self.mode = setup["mode"]
        self.levels = setup["levels"]
        self.residual = ContextResidual(feature_width(base.candidate), counts)
        self.residual.load_state_dict(setup["weights"], strict=True)

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, baseline = self.base(raw, dataset)
        features = thermal_context(self.candidate, corrected)
        scores = self.residual(features, dataset, self.mode, raw.shape[-2:])
        return corrected, baseline.float() + self.levels[dataset] * scores
