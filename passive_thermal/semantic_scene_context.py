"""Measure whole-image thermal evidence independently of dense class scores."""

import torch
from torch import nn
from torch.nn import functional as F

from .edge_gradient_radflow import EdgeGradientRadFlow
from .semantic_context_radflow import tiled_logits


def observe_scene(pipe, raw, dataset):
    corrected = pipe(raw)
    fraction = pipe.context_amount
    model = pipe.candidate
    tiles = tiled_logits(model, corrected, dataset) if fraction > 0 else None
    source = (corrected.float() - .5) / .25
    features = []
    for stage in model.backbone.stages:
        source = stage(source)
        features.append(source)
    scene = source.float()
    vector = torch.cat((scene.mean((-2, -1)), scene.amax((-2, -1))), dim=1)
    if fraction == 1:
        return corrected, tiles, vector
    size = features[0].shape[-2:]
    projected = [F.interpolate(layer(value), size=size, mode="bilinear", align_corners=False)
                 for layer, value in zip(model.backbone.projections, features, strict=True)]
    scores = model.heads[dataset](model.backbone.fuse(torch.cat(projected[::-1], dim=1)))
    logits = F.interpolate(scores.float(), size=corrected.shape[-2:], mode="bilinear", align_corners=False)
    return corrected, torch.lerp(logits, tiles, fraction) if fraction > 0 else logits, vector


class ScenePresenceCalibrator(nn.Module):
    def __init__(self, table):
        super().__init__()
        for field in ("center", "scale", "projection", "weight", "intercept", "prior", "supported"):
            self.register_buffer(field, table[field])

    def forward(self, vector):
        standardized = ((vector - self.center) / self.scale).clamp(-6., 6.)
        features = standardized @ self.projection
        evidence = features @ self.weight + self.intercept
        return (F.logsigmoid(evidence.float()) - self.prior.log()).clamp(-1., 1.) * self.supported


class SemanticScenePresenceRadFlow(EdgeGradientRadFlow):
    def __init__(self, base, tables, amount):
        super().__init__(base)
        self.presence = nn.ModuleDict({name: ScenePresenceCalibrator(table) for name, table in tables.items()})
        self.presence_amount = amount

    def forward(self, raw, dataset=None):
        if dataset is None or self.presence_amount == 0:
            return super().forward(raw, dataset)
        corrected, logits, vector = observe_scene(self, raw, dataset)
        unchanged = (corrected == raw).flatten(1).all(1)
        if not unchanged.any():
            return corrected, logits
        output = logits.clone()
        adjust = self.presence[dataset](vector[unchanged])
        output[unchanged] = logits[unchanged] + self.presence_amount * adjust[..., None, None]
        return corrected, output
