"""Learn bounded full-class corrections from a thermal structure observation."""

import torch
from torch import nn
from torch.nn import functional as F

from .unified_radflow import projection


MODES = ("centered", "axis_invariant")


def observation(raw, corrected, mode):
    raw = raw.float()
    centered = raw - raw.mean(dim=(-2, -1), keepdim=True)
    feature = projection(centered) if mode == "axis_invariant" else centered
    return torch.cat((corrected.float() - .5, feature), dim=1)


class ThermalStructureResidual(nn.Module):
    def __init__(self, class_counts):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, 7, stride=4, padding=3), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GroupNorm(4, 32), nn.SiLU(),
        )
        self.heads = nn.ModuleDict({name: nn.Conv2d(32, classes, 1) for name, classes in class_counts.items()})
        for head in self.heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, raw, corrected, domain, mode):
        values = self.heads[domain](self.features(observation(raw, corrected, mode)))
        resized = F.interpolate(values.float(), size=raw.shape[-2:], mode="bilinear", align_corners=False)
        return 2. * resized.tanh()


class ThermalStructureRadFlow(nn.Module):
    def __init__(self, base, class_counts, configuration):
        super().__init__()
        self.base = base
        self.mode = configuration["mode"]
        self.levels = configuration["levels"]
        self.residual = ThermalStructureResidual(class_counts)
        self.residual.load_state_dict(configuration["weights"], strict=True)

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset is None or not self.levels[dataset]:
            return self.base(raw, dataset)
        corrected, predicted = self.base(raw, dataset)
        residual = self.residual(raw, corrected, dataset, self.mode)
        return corrected, predicted.float() + self.levels[dataset] * residual
