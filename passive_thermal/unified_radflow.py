"""RadFlow with one radiometric output shared by all downstream tasks."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_correction import digest
from .comparison_restoration import RF19
from .native_detail_study import example, frozen
from .segformer import ThermalSegFormer
from .study import load


def axis_terms(image):
    mean = image.mean((-2, -1), keepdim=True)
    return image.mean(-2, keepdim=True) - mean, image.mean(-1, keepdim=True) - mean


def projection(image):
    column, row = axis_terms(image)
    return image - column - row


def curvature(value):
    left = torch.cat((value[..., :1], value[..., :-1]), dim=-1)
    right = torch.cat((value[..., 1:], value[..., -1:]), dim=-1)
    return value - (left + right) / 2


class AxisEvidence(nn.Module):
    """Cross-band agreement conditions how much of an axis profile to remove."""

    def __init__(self, width=32):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv1d(17, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, dilation=3, padding=6), nn.GELU())
        self.mix = nn.Conv1d(width, 2, 1)
        nn.init.zeros_(self.mix.weight)
        with torch.no_grad():
            self.mix.bias.copy_(torch.tensor([3.0, -3.0]))

    def forward(self, raw, difference, raw_axis, proposed_axis):
        raw_axis, proposed_axis = raw_axis.squeeze(-2), proposed_axis.squeeze(-2)
        features = [raw_axis, proposed_axis, curvature(raw_axis), curvature(proposed_axis),
                    raw.mean(-2) - 0.5]
        for observed, update in zip(raw.chunk(4, dim=-2), difference.chunk(4, dim=-2), strict=True):
            line = observed.mean(-2)
            features.extend((curvature(line), update.mean(-2),
                             observed.var(-2, unbiased=False).clamp_min(1e-8).sqrt()))
        encoded = self.local(torch.cat(features, dim=1) * 16)
        prior, full_removal = self.mix(encoded).sigmoid().split(1, dim=1)
        update = prior * proposed_axis
        update = update + full_removal * (raw_axis - update)
        update = update - update.mean(-1, keepdim=True)
        return update.unsqueeze(-2), encoded.mean(-1)


class UnifiedRadFlow(nn.Module):
    def __init__(self, class_counts, encoder_path):
        super().__init__()
        self.axis = AxisEvidence()
        self.gate = nn.Sequential(nn.Linear(72, 32), nn.GELU(), nn.Linear(32, 2))
        with torch.no_grad():
            self.gate[-1].bias[1] = 2.0
        self.register_buffer("threshold", torch.tensor(0.5))
        self.backbone = ThermalSegFormer(1, "raw")
        self.backbone.load_imagenet_encoder(encoder_path)
        self.backbone.head = nn.Identity()
        self.heads = nn.ModuleDict({name: nn.Conv2d(256, classes, 1) for name, classes in class_counts.items()})

    def correct(self, raw, prior):
        raw, prior = raw.float(), prior.float()
        difference = raw - prior
        raw_c, raw_r = axis_terms(raw)
        prior_c, prior_r = axis_terms(difference)
        col, col_features = self.axis(raw, difference, raw_c, prior_c)
        row, row_features = self.axis(raw.transpose(-1, -2), difference.transpose(-1, -2),
                                      raw_r.transpose(-1, -2), prior_r.transpose(-1, -2))

        def magnitude(value):
            return value.abs().mean((-2, -1)) * 16

        summaries = [magnitude(curvature(value)) for value in
                     (raw_c, raw_r.transpose(-1, -2), prior_c, prior_r.transpose(-1, -2))]
        summaries.extend((magnitude(difference), magnitude(projection(difference)),
                          (raw <= 0).float().mean((-2, -1)), (raw >= 1).float().mean((-2, -1))))
        decision, gain = self.gate(torch.cat([col_features, row_features, *summaries], dim=1)).chunk(2, dim=1)
        probability, gain = decision.sigmoid()[..., None, None], gain.sigmoid()[..., None, None]
        # The gain branch may retain the validated RF19 spatial residual.
        # Independent row/column estimates act only in the ambiguous subspace.
        residual = projection(difference) + difference.mean((-2, -1), keepdim=True)
        candidate = (raw - col - row.transpose(-1, -2) - gain * residual).clamp(0, 1)
        accept = probability > self.threshold
        if self.training:
            selected = accept.to(raw.dtype) + (probability - probability.detach())
            restored = raw + selected * (candidate - raw)
        else:
            restored = torch.where(accept, candidate, raw)
        return restored, candidate, decision, gain

    def segment(self, image, dataset):
        features = []
        source = (image.float() - 0.5) / 0.25
        for stage in self.backbone.stages:
            source = stage(source)
            features.append(source)
        size = features[0].shape[-2:]
        outputs = [F.interpolate(layer(value), size=size, mode="bilinear", align_corners=False)
                   for layer, value in zip(self.backbone.projections, features, strict=True)]
        logits = self.heads[dataset](self.backbone.fuse(torch.cat(outputs[::-1], dim=1)))
        return F.interpolate(logits.float(), size=image.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, raw, prior, dataset=None):
        restored = self.correct(raw, prior)[0]
        return restored if dataset is None else (restored, self.segment(restored, dataset))


def reference(device):
    folder = RF19 / "rounds/r05"
    decision = load(folder / "decision_metrics.json")
    checkpoint = folder / "weights/mean.pt"
    if digest(checkpoint) != decision["sha256"]:
        raise ValueError("RF19 proposal checkpoint changed.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, bias, development, inputs = frozen(RF19, {**saved["config"], "device": device})
    model.load_state_dict(saved["state"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    return model, bias, decision["option"], development, inputs


@torch.no_grad()
def propose(raw, model, bias, option):
    height, width = raw.shape[-2:]
    raw = F.pad(raw.float().clamp(0, 1), (0, (-width) % 16, 0, (-height) % 16), mode="replicate")
    outputs = []
    for sample in raw.split(1):
        _, _, baseline, prior, _, support = example(model, bias, sample, sample)
        output = model(sample, baseline, prior, support, option["strength"], option["kind"])
        outputs.append(output[..., :height, :width].clamp(0, 1))
    return torch.cat(outputs)
