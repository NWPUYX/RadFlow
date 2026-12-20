"""Observation operator and semantic model for passive civilian thermograms."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def high_frequency_profile(profile):
    width = min(9, 2 * profile.shape[-1] - 1)
    radius = width // 2
    smooth = F.pad(profile, (radius, radius), mode='replicate').unfold(-1, width, 1).median(-1).values
    estimate = profile - smooth
    return estimate - estimate.mean(-1, keepdim=True)


def observe(sample, center):
    """Apply a fixed, zero-mean detector correction and decompose its scene candidate."""
    frame = sample['image'].to(torch.float64)
    batch, _, height, width = frame.shape
    mean = frame.mean((-2, -1), keepdim=True)
    rows = frame.mean(-1, keepdim=True) - mean
    columns = frame.mean(-2, keepdim=True) - mean
    invariant = frame - rows - columns
    calibrated_row = sample['row_center'][:, None, :, None]
    calibrated_col = sample['column_center'][:, None, None, :]
    if center == 'projected':
        row_center, col_center = rows, columns
    elif center == 'highpass':
        row_center = high_frequency_profile(rows.squeeze(-1)).unsqueeze(-1)
        col_center = high_frequency_profile(columns.squeeze(-2)).unsqueeze(-2)
    elif center == 'zero':
        row_center, col_center = torch.zeros_like(rows), torch.zeros_like(columns)
    else:
        row_center, col_center = calibrated_row, calibrated_col
    row_radii = sample['row_radius'][:, None, :, None]
    col_radii = sample['column_radius'][:, None, None, :]
    row_radii = torch.minimum(row_radii, (row_radii.sum(-2, keepdim=True) - row_radii).clamp_min(0))
    col_radii = torch.minimum(col_radii, (col_radii.sum(-1, keepdim=True) - col_radii).clamp_min(0))
    radius = torch.cat((row_radii.expand(batch, 1, height, width), col_radii.expand(batch, 1, height, width)), 1)
    profiles = torch.cat(((rows - row_center).expand(batch, 1, height, width),
                          (columns - col_center).expand(batch, 1, height, width)), 1)
    restored = frame - row_center - col_center
    calibrated = frame - calibrated_row - calibrated_col
    shift = torch.cat(((row_center - calibrated_row).expand(batch, 1, height, width),
                       (col_center - calibrated_col).expand(batch, 1, height, width)), 1)
    supported = sample['supported'].reshape(batch, 1, 1, 1)
    bound = radius.sum(1, keepdim=True)
    nan = torch.full_like(restored, float('nan'))
    return {
        'invariant': invariant, 'restored': restored, 'calibrated': calibrated,
        'profiles': profiles, 'radius': radius, 'shift': shift,
        'row_radius': row_radii[:, 0, :, 0], 'column_radius': col_radii[:, 0, 0, :],
        'lower': torch.where(supported, calibrated - bound, nan),
        'upper': torch.where(supported, calibrated + bound, nan), 'supported': supported,
    }


def lower_margin(logits, slopes, radii, reference):
    reference_score = logits.gather(1, reference)
    reference_slopes = slopes.gather(1, reference.unsqueeze(2).expand(-1, -1, 2, -1, -1))
    penalty = ((reference_slopes - slopes).abs() * radii.unsqueeze(1)).sum(2)
    return (reference_score - logits - penalty).scatter(1, reference, math.inf).amin(1, keepdim=True)


class SceneModel(nn.Module):
    def __init__(self, classes, variant='axial'):
        super().__init__()
        self.classes = classes
        self.variant = variant
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=4, dilation=4), nn.GELU(),
        )
        self.head = nn.Conv2d(16, classes * (3 if variant == 'axial' else 1), 1)

    def forward(self, sample, obs):
        source = {
            'axial': obs['invariant'], 'project': obs['invariant'],
            'restore': obs['restored'], 'raw': sample['image'], 'augment': sample['image'],
        }[self.variant]
        params = self.head(self.stem(source.to(self.stem[0].weight.dtype))).to(torch.float64)
        if self.variant == 'axial':
            batch, _, height, width = params.shape
            params = params.reshape(batch, self.classes, 3, height, width)
            slopes = params[:, :, 1:]
            logits = params[:, :, 0] + (slopes * obs['profiles'].unsqueeze(1)).sum(2)
        else:
            logits = params
            slopes = None
        label = logits.argmax(1, keepdim=True)
        if slopes is None:
            margin = torch.full_like(logits[:, :1], torch.nan)
            bound_logits = logits
        else:
            bound_logits = logits + (slopes * obs['shift'].unsqueeze(1)).sum(2)
            margin = lower_margin(bound_logits, slopes, obs['radius'], label)
            margin = torch.where(obs['supported'], margin, torch.nan)
        return {'logits': logits, 'bound_logits': bound_logits, 'slopes': slopes, 'label': label,
                'margin': margin, 'stable': margin > 0}


def training_loss(output, obs, target, ignore_index, margin_weight):
    valid = target != ignore_index
    if not valid.any():
        return None
    loss = F.cross_entropy(output['logits'], target, ignore_index=ignore_index)
    supported = valid & obs['supported'][:, 0]
    if output['slopes'] is not None and margin_weight and supported.any():
        reference = target.masked_fill(~valid, 0).unsqueeze(1)
        lower = lower_margin(output['bound_logits'], output['slopes'], obs['radius'], reference)[:, 0]
        loss = loss + margin_weight * F.softplus(-lower[supported]).mean()
    return loss
