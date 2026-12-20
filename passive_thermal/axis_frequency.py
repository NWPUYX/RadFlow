"""Preserve observed low-frequency axis levels on the additive route."""

import torch
from torch.nn import functional as F

from .unified_radflow import axis_terms, projection


def lowpass(profile, sigma):
    shape = profile.shape
    signal = profile.reshape(-1, 1, shape[-1])
    radius = min(3 * sigma, shape[-1] - 1)
    offsets = torch.arange(-radius, radius + 1, device=profile.device, dtype=profile.dtype)
    kernel = (-.5 * (offsets / sigma).square()).exp()
    smooth = F.conv1d(F.pad(signal, (radius, radius), mode="reflect"),
                      (kernel / kernel.sum()).reshape(1, 1, -1)).view(shape)
    return smooth - smooth.mean(-1, keepdim=True)


def retained_output(model, raw, prior, sigma):
    output, _, _, _, _, route = model.choices(raw, prior)
    if not (route == 1).any():
        return output
    fixed = projection(raw)
    latent = model.completion.features((fixed - .5) * 4)
    columns = model.completion.estimate(latent).unsqueeze(-2)
    rows = model.completion.estimate(latent.transpose(-1, -2)).unsqueeze(-1)
    raw_columns, raw_rows = axis_terms(raw)
    column_level = lowpass(raw_columns - columns, sigma)
    row_level = lowpass((raw_rows - rows).transpose(-1, -2), sigma).transpose(-1, -2)
    retained = (fixed + columns + rows + column_level + row_level).clamp(0, 1)
    return torch.where((route == 1).view(-1, 1, 1, 1), retained, output)
