"""Fit supported detail to sensor gradients that cancel the column offset."""

import torch
from torch.nn.functional import pad

from .native_detail import zero_level_box
from .native_gain_calibration import band_moments


def opposite_band_gain(raw_delta, base_delta, valid):
    """Estimate each half's gain from disjoint rows, shrinking weak evidence to unity."""
    raw_bands = raw_delta.tensor_split(2, dim=-2)
    base_bands = base_delta.tensor_split(2, dim=-2)
    masks = valid.tensor_split(2, dim=-2)
    estimates = []
    for raw, base, mask in zip(raw_bands, base_bands, masks, strict=True):
        energy = (base.square() * mask).sum(-2, keepdim=True)
        covariance = (base * raw * mask).sum(-2, keepdim=True)
        ridge = (3. / 255) ** 2 * mask.sum(-2, keepdim=True).clamp_min(1)
        estimates.append(((covariance + ridge) / (energy + ridge)).clamp(.80, 1.25))
    return torch.cat((estimates[1].expand_as(raw_bands[0]), estimates[0].expand_as(raw_bands[1])), dim=-2)


def _split_gain_readings(observed, prior, support):
    base = prior.clamp(0, 1)
    interior = (observed > 1 / 255) & (observed < 254 / 255) & support
    valid = interior[..., 1:, :] & interior[..., :-1, :]
    reference = base.diff(dim=-2)
    gain = opposite_band_gain(observed.diff(dim=-2), reference, valid) - 1
    supported = []
    for band, mask in zip(reference.tensor_split(2, dim=-2), valid.tensor_split(2, dim=-2), strict=True):
        count = mask.sum(-2, keepdim=True)
        energy = (band.square() * mask).sum(-2, keepdim=True)
        supported.append((count >= .25 * band.size(-2)) & (energy >= count * (3. / 255) ** 2))
    return gain[..., :1, :], gain[..., -1:, :], supported[0] & supported[1]


def split_gain_statistics(observed, prior, support):
    """Return the coherent gain signal and the per-column split disagreement."""
    first, second, columns = _split_gain_readings(observed, prior, support)
    total = columns.sum(-1, keepdim=True).clamp_min(1)
    agreement_error = (first - second).abs()
    first = first - (first * columns).sum(-1, keepdim=True) / total
    second = second - (second * columns).sum(-1, keepdim=True) / total
    coherence = ((first * second * columns).sum(-1, keepdim=True) / total).clamp_min(0).sqrt()
    disagreement = (((first - second).square() * columns).sum(-1, keepdim=True) / total).sqrt()
    return coherence, disagreement, agreement_error, columns


def _gain_contrast_floor(first, second, columns):
    """Measure shared detector variation after removing smooth cross-column nuisance."""
    edges = columns[...,1:]&columns[...,:-1]
    if edges.size(-1) == 0:
        return torch.zeros_like(first[..., :1])
    product = .5*first.diff(dim=-1)*second.diff(dim=-1)*edges
    count = edges.sum(dim=-1,keepdim=True).clamp_min(1)
    average = product.sum(dim=-1,keepdim=True)/count
    residual = product-average*edges
    blocks = min(8,edges.size(-1))
    occupied = torch.stack([part.any(dim=-1,keepdim=True) for part in edges.tensor_split(blocks,dim=-1)]).sum(dim=0)
    squared = torch.stack([part.sum(dim=-1,keepdim=True).square()
                           for part in residual.tensor_split(blocks,dim=-1)]).sum(dim=0)
    uncertainty = (squared*occupied/(occupied-1).clamp_min(1)).sqrt()/count
    return ((average-2*uncertainty).clamp_min(0)*(occupied>=2)).sqrt()


def gain_contrast_evidence(observed, prior, support):
    return _gain_contrast_floor(*_split_gain_readings(observed,prior,support))


def column_gain_evidence(observed, prior, support):
    coherence, disagreement, _, columns = split_gain_statistics(observed, prior, support)
    return {'coherent_gain_rms': float(coherence), 'split_disagreement_rms': float(disagreement),
            'eligible_fraction': float(columns.float().mean())}


def gain_confidence_blend(observed, prior, support, learned, strength, *, column_guard):
    coherence, _, agreement_error, columns = split_gain_statistics(observed, prior, support)
    mixed = ((coherence - .008) / .010).clamp(0, 1)
    effective_gain = 1 + mixed * (learned - 1)
    if not column_guard:
        return effective_gain, strength
    confidence = ((.090 - agreement_error) / .055).clamp(0, 1) * columns
    return effective_gain, strength * (1 - mixed + mixed * confidence)


def recover_native_affine_detail(observed, prior, support, strength, cap, *, mode='unit', column_gain=None):
    """Invert the native affine response on unsaturated pixels at fixed column mean."""
    base = prior.clamp(0, 1)
    valid = (observed > 1 / 255) & (observed < 254 / 255)
    active = valid & support
    if column_gain is not None:
        gains = (column_gain,)
    elif mode == 'unit':
        gains = (1.,)
    else:
        estimates = []
        for raw, reference, mask in zip(observed.tensor_split(2, dim=-2), base.tensor_split(2, dim=-2),
                                        valid.tensor_split(2, dim=-2), strict=True):
            count = mask.sum(-2, keepdim=True)
            raw_centred = raw - (raw * mask).sum(-2, keepdim=True) / count.clamp_min(1)
            ref_centred = reference - (reference * mask).sum(-2, keepdim=True) / count.clamp_min(1)
            covariance = (raw_centred * ref_centred * mask).sum(-2, keepdim=True)
            variance = (ref_centred.square() * mask).sum(-2, keepdim=True)
            ridge = (.015 ** 2) * count.clamp_min(1)
            estimate = ((covariance + ridge) / (variance + ridge)).clamp(.75, 1.25)
            estimates.append(torch.where((count >= .25 * raw.size(-2)) & (variance > ridge), estimate, 1.))
        if mode == 'crossfit':
            gains = tuple(reversed(estimates))
        elif mode == 'consensus':
            first, second = estimates
            gains = (torch.where((first-second).abs() < .06, .5 * (first+second), 1.),)
        else:
            raise ValueError(f'Unknown native affine mode: {mode}')
    updates = []
    for raw, reference, mask, gain in zip(observed.tensor_split(len(gains), dim=-2),
                                          base.tensor_split(len(gains), dim=-2),
                                          active.tensor_split(len(gains), dim=-2), gains, strict=True):
        difference = raw / gain - reference
        level = (difference * mask).sum(-2, keepdim=True) / mask.sum(-2, keepdim=True).clamp_min(1)
        updates.append((difference - level) * mask)
    correction = zero_level_box(torch.cat(updates, dim=-2) * strength, base, active, cap)
    return torch.where(active, base + correction, prior)


@torch.no_grad()
def censored_readout_candidate(observed, reference, *, fit_gain):
    """Project clipped readings to bounds consistent with separate interior row fits."""
    interior = (observed > 1/255) & (observed < 254/255)
    upper, lower, reliable = [], [], []
    for raw, scene, measured in zip(observed.tensor_split(4, dim=-2), reference.tensor_split(4, dim=-2),
                                    interior.tensor_split(4, dim=-2), strict=True):
        log_slope, _, corr, spread, count = band_moments(raw, scene, measured)
        gain = log_slope.exp().unsqueeze(-2) if fit_gain else 1.
        residual = (raw + .5/255 - scene*gain).masked_fill(~measured, float('nan'))
        bias = residual.nanmedian(dim=-2, keepdim=True).values.nan_to_num()
        deviation = (residual-bias).abs().nanmedian(dim=-2, keepdim=True).values.nan_to_num()
        tolerance = 1/255 + 2.5*deviation
        lower.append((1-bias-tolerance)/gain)
        upper.append((1/255-bias+tolerance)/gain)
        valid = count >= .25
        if fit_gain:
            valid &= (corr >= .85) & (spread >= 6/255)
        reliable.append(valid.unsqueeze(-2))
    eligible = torch.cat(reliable, dim=-2)
    ceiling = torch.cat(upper, dim=-2).masked_fill(~eligible, -torch.inf).amax(dim=-2, keepdim=True)
    floor = torch.cat(lower, dim=-2).masked_fill(~eligible, torch.inf).amin(dim=-2, keepdim=True)
    enough = eligible.sum(dim=-2, keepdim=True) >= 2
    clip_low = enough & (observed <= 0) & (reference > ceiling)
    clip_high = enough & (observed >= 1) & (reference < floor)
    result = torch.where(clip_low, ceiling.clamp(0, 1), torch.where(clip_high, floor.clamp(0, 1), reference))
    return result, clip_low | clip_high


def integrate_sensor_gradient(observed, prior, support, strength, cap, *, crossfit):
    base = prior.clamp(0, 1)
    interior = (observed > 1 / 255) & (observed < 254 / 255)
    raw, reference = observed.diff(dim=-2), base.diff(dim=-2)
    valid = interior[..., 1:, :] & interior[..., :-1, :]
    measured = valid & (support[..., 1:, :] | support[..., :-1, :])
    gain = opposite_band_gain(raw, reference, valid) if crossfit else 1.
    target = (raw / gain - reference) * strength
    # The masked difference adjoint is a divergence. A small anchor controls
    # unobserved low frequencies while the column mean stays fixed.
    count = support.sum(-2, keepdim=True).clamp_min(1)
    update = torch.zeros_like(base)
    for _ in range(12):
        error = (update.diff(dim=-2) - target) * measured
        gradient = pad(error, (0, 0, 1, 0)) - pad(error, (0, 0, 0, 1))
        update = (update - .18 * (gradient + .25 * update)) * support
        update = update - support * (update.sum(-2, keepdim=True) / count)
    correction = zero_level_box(update, base, support, cap)
    return torch.where(support, base + correction, prior)
