"""Native 8-bit thermal restoration diagnostics and observation-only gates."""

import torch
from torch.nn import functional as F

from .metrics import gradients


DN_SCALE = 255.0
REGIONS = ('full', 'low_texture', 'vertical_edge')


def _check_image(image, name):
    if image.ndim != 4 or image.shape[1] != 1 or min(image.shape) < 1 or not image.is_floating_point():
        raise ValueError(f'{name} must be a nonempty floating tensor [B, 1, H, W]')


def _check_edge_settings(edge_threshold_dn, edge_span, edge_persistence):
    if edge_threshold_dn <= 0 or edge_span < 3 or edge_span % 2 != 1 or not 0 < edge_persistence <= 1:
        raise ValueError('Require positive edge threshold, odd edge span >= 3, and persistence in (0, 1]')


def _vertical_edge_pairs(horizontal, valid, threshold, span, persistence):
    """Select strong horizontal differences with same-sign vertical support."""
    if horizontal.shape[-2] < 3 or horizontal.shape[-1] == 0:
        return torch.zeros_like(valid)

    def count_along_height(mask):
        return F.avg_pool2d(mask.float(), (span, 1), stride=1, padding=(span // 2, 0), divisor_override=1)

    needed = (persistence * count_along_height(torch.ones_like(valid))).clamp_min(3)
    positive = (horizontal >= threshold) & valid
    negative = (horizontal <= -threshold) & valid
    return (positive & (count_along_height(positive) >= needed)) | (negative & (count_along_height(negative) >= needed))


def _endpoints(pairs, template):
    pixels = torch.zeros_like(template, dtype=torch.bool)
    pixels[..., :-1] |= pairs
    pixels[..., 1:] |= pairs
    return pixels


def reference_masks(clean, *, edge_threshold_dn=8.0, edge_span=9, edge_persistence=0.75,
                    low_texture_threshold_dn=2.0, low_texture_window=7):
    """Make fixed clean-source ROIs with thresholds in original 8-bit DN.

    Input uses a fixed linear [0, 1] scale at native resolution. Low texture
    means a small local mean of the absolute vertical gradient. A persistent
    vertical edge contributes both pixels of each qualifying horizontal pair.
    Pixel ROIs may overlap. Pair locations are retained for gradient scoring.
    """
    _check_image(clean, 'clean')
    _check_edge_settings(edge_threshold_dn, edge_span, edge_persistence)
    if low_texture_threshold_dn < 0 or low_texture_window < 1 or low_texture_window % 2 != 1:
        raise ValueError('Require nonnegative low-texture threshold and a positive odd window')
    if not (torch.isfinite(clean) & (clean >= 0) & (clean <= 1)).all():
        raise ValueError('clean must be finite and lie in the fixed [0, 1] range')

    # Recover integer DN from decoded 8-bit normalized pixels before applying
    # thresholds, so an exact 8-DN edge is not changed by float conversion.
    vertical, horizontal = gradients((clean.to(torch.float64) * DN_SCALE).round())
    adjacent_vertical = torch.maximum(F.pad(vertical.abs(), (0, 0, 1, 0)),
                                      F.pad(vertical.abs(), (0, 0, 0, 1)))
    local_vertical = F.avg_pool2d(adjacent_vertical, low_texture_window, stride=1,
                                 padding=low_texture_window // 2, count_include_pad=False)
    edge_pairs = _vertical_edge_pairs(horizontal, torch.ones_like(horizontal, dtype=torch.bool),
                                      edge_threshold_dn, edge_span, edge_persistence)
    return {
        'full': torch.ones_like(clean, dtype=torch.bool),
        'low_texture': local_vertical <= low_texture_threshold_dn,
        'vertical_edge': _endpoints(edge_pairs, clean),
        'vertical_edge_pairs': edge_pairs,
    }


def score_restoration(clean, prediction, fixed_bias, masks=None, *, worsening_tolerance_dn=0.0):
    """Return per-image additive sufficient statistics on the same fixed ROIs.

    Each value is a tensor of shape [B]. Error sums use normalized intensity,
    and worsening means a strictly larger absolute pixel error than fixed_bias
    (plus any explicit tolerance). Empty ROIs return zero counts and sums.
    Apply the experiment's output clipping before calling this function.
    """
    _check_image(clean, 'clean')
    if worsening_tolerance_dn < 0:
        raise ValueError('worsening_tolerance_dn must be nonnegative')
    for name, value in (('prediction', prediction), ('fixed_bias', fixed_bias)):
        if value.shape != clean.shape or value.device != clean.device or not value.is_floating_point():
            raise ValueError(f'{name} must match clean in shape and device, and be floating point')
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} must be finite for paired scoring')
    if masks is None:
        masks = reference_masks(clean)
    elif not torch.isfinite(clean).all():
        raise ValueError('clean must be finite for paired scoring')

    error = prediction.to(torch.float64) - clean.to(torch.float64)
    absolute = error.abs()
    bias_absolute = (fixed_bias.to(torch.float64) - clean.to(torch.float64)).abs()
    worsened = absolute > bias_absolute + worsening_tolerance_dn / DN_SCALE
    horizontal_error = error.diff(dim=-1).abs()

    result = {}
    dims = (1, 2, 3)
    for name in REGIONS:
        mask = masks[name]
        pair_mask = masks['vertical_edge_pairs'] if name == 'vertical_edge' else mask[..., :-1] & mask[..., 1:]
        if (mask.shape != clean.shape or pair_mask.shape != horizontal_error.shape
                or mask.dtype != torch.bool or pair_mask.dtype != torch.bool
                or mask.device != clean.device or pair_mask.device != clean.device):
            raise ValueError(f'ROI {name} must have matching boolean native pixel and pair masks')
        result[name] = {
            'pixels': mask.sum(dims),
            'absolute_error_sum': absolute.masked_fill(~mask, 0).sum(dims),
            'squared_error_sum': absolute.square().masked_fill(~mask, 0).sum(dims),
            'worsened_pixels': (worsened & mask).sum(dims),
            'edge_horizontal_pairs': pair_mask.sum(dims),
            'edge_horizontal_absolute_error_sum': horizontal_error.masked_fill(~pair_mask, 0).sum(dims),
        }
    return result


def observation_column_gate(observed, *, edge_threshold_dn=8.0, edge_span=9, edge_persistence=0.75,
                            min_edge_fraction=0.08, saturation_margin_dn=1.0, min_usable_fraction=0.5,
                            min_texture_spread_dn=8.0, protect_unresolved=False):
    """Screen columns using only the observed native frame.

    The centered edge proxy removes each column-pair median before measuring
    persistent edges. It can miss a real edge spanning all rows. The raw proxy
    also responds to constant column stripes. protect_unresolved uses that more
    conservative proxy when making column_usable. Boolean gates and numerical
    summaries all have shape [B, 1, 1, W]. Texture spread is on usable rows.
    """
    _check_image(observed, 'observed')
    _check_edge_settings(edge_threshold_dn, edge_span, edge_persistence)
    if (not 0 < min_edge_fraction <= 1 or not 0 < min_usable_fraction <= 1
            or not 0 <= saturation_margin_dn < DN_SCALE / 2 or min_texture_spread_dn < 0):
        raise ValueError('Invalid observation-gate fractions, saturation margin, or texture threshold')

    frame = observed.to(torch.float32)
    margin = saturation_margin_dn / DN_SCALE
    valid = torch.isfinite(frame) & (frame > margin) & (frame < 1 - margin)
    row_count = valid.sum(dim=-2, keepdim=True)
    usable_fraction = row_count / frame.shape[-2]
    usable_values = frame.masked_fill(~valid, 0)
    mean = usable_values.sum(dim=-2, keepdim=True) / row_count.clamp_min(1)
    variance = ((usable_values - mean).square().masked_fill(~valid, 0).sum(dim=-2, keepdim=True)
                / row_count.clamp_min(1))
    texture_spread_dn = DN_SCALE * variance.sqrt()
    texture_usable = (row_count >= 2) & (texture_spread_dn >= min_texture_spread_dn)

    pair_valid = valid[..., :-1] & valid[..., 1:]
    horizontal = frame.diff(dim=-1)
    center = horizontal.masked_fill(~pair_valid, float('nan')).nanmedian(dim=-2, keepdim=True).values
    centered = horizontal - center.nan_to_num(0)
    threshold = edge_threshold_dn / DN_SCALE
    edge_pairs = _vertical_edge_pairs(centered, pair_valid, threshold, edge_span, edge_persistence)
    raw_pairs = _vertical_edge_pairs(horizontal, pair_valid, threshold, edge_span, edge_persistence)
    columns = frame[..., :1, :]
    edge_proxy = _endpoints(edge_pairs.float().mean(dim=-2, keepdim=True) >= min_edge_fraction, columns)
    raw_edge_proxy = _endpoints(raw_pairs.float().mean(dim=-2, keepdim=True) >= min_edge_fraction, columns)
    protected = edge_proxy | raw_edge_proxy if protect_unresolved else edge_proxy
    return {
        'edge_proxy': edge_proxy, 'raw_edge_proxy': raw_edge_proxy,
        'texture_usable': texture_usable, 'column_usable': texture_usable & (usable_fraction >= min_usable_fraction) & ~protected,
        'usable_rows': row_count, 'usable_fraction': usable_fraction, 'texture_spread_dn': texture_spread_dn,
    }
