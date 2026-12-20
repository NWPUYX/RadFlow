"""Add locally normalized thermal contrast to the first semantic patch embedding."""

import torch
from torch import nn
from torch.nn import functional as F


STATE_KEY = "backbone.stages.0.patch.contrast_weight"
WINDOW = 31
NOISE_FLOOR = 8. / 255.


def local_contrast(image):
    image = image.float()
    moments = torch.cat((image, image.square()), dim=1)
    radius = WINDOW // 2
    moments = F.avg_pool2d(F.pad(moments, (radius, radius, 0, 0), mode="replicate"), (1, WINDOW), stride=1)
    moments = F.avg_pool2d(F.pad(moments, (0, 0, radius, radius), mode="replicate"), (WINDOW, 1), stride=1)
    center, second = moments.chunk(2, dim=1)
    scale = (second - center.square()).clamp_min(NOISE_FLOOR ** 2).sqrt()
    return ((image - center) / scale).clamp(-3., 3.)


class LocalContrastPatch(nn.Module):
    def __init__(self, base, weight=None):
        super().__init__()
        self.weight = base.weight
        self.bias = base.bias
        self.stride = base.stride
        self.padding = base.padding
        self.contrast_weight = nn.Parameter(torch.zeros_like(base.weight) if weight is None else weight.to(base.weight))

    def forward(self, image):
        absolute = F.conv2d(image, self.weight, self.bias, stride=self.stride, padding=self.padding)
        normalized = local_contrast(image)
        residual = F.conv2d(normalized, self.contrast_weight, stride=self.stride, padding=self.padding)
        return absolute + residual


def attach_local_contrast(model, weight=None):
    stem = model.backbone.stages[0]
    patch = stem.patch
    if type(patch) is not nn.Conv2d or patch.in_channels != 1 or patch.kernel_size != (7, 7):
        raise ValueError("Local thermal contrast requires the native single-channel MiT stem.")
    if weight is not None and (not isinstance(weight, torch.Tensor) or weight.shape != patch.weight.shape or
                               weight.dtype != patch.weight.dtype or not weight.isfinite().all()):
        raise ValueError("Invalid local thermal contrast tensor.")
    stem.patch = LocalContrastPatch(patch, weight)
    return stem.patch.contrast_weight
