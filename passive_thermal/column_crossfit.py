"""Check a proposed column-level update against held-out rows and fixed side references."""

import torch
from torch.nn import functional as F


def side_evidence(observed, prior, agreement_dn, radius):
    width = prior.shape[-1]
    padded = F.pad(prior, (radius, radius, 0, 0), mode='replicate')
    sides = []
    for direction in (-1, 1):
        start = radius + direction
        near = padded[..., start:start+width]
        start += direction
        middle = padded[..., start:start+width]
        reference = 2 * near - middle
        if radius == 3:
            start += direction
            far = padded[..., start:start+width]
            reference = torch.stack((reference, (3*near-far)*.5, 3*middle-2*far)).median(0).values
        sides.append(reference)
    left, right = sides
    available = (observed > 0) & (observed < 1)
    valid = available.unfold(-1, 2*radius+1, 1).all(-1)
    support = F.pad(valid, (radius, radius), value=False) & ((left-right).abs() * 255 <= agreement_dn)
    misfit = prior - torch.cat((left, right), dim=-3)
    return misfit, support


def minimum_side_gain(evidence, delta, side_slack_dn=0.):
    misfit, support = evidence
    improvement = misfit.abs() - (misfit-delta).abs()
    count = support.sum(-2, keepdim=True).clamp_min(1)
    gains = improvement.masked_fill(~support, 0).sum(-2, keepdim=True) / count * 255
    worst = gains.amin(dim=-3, keepdim=True)
    return torch.minimum(gains.mean(dim=-3, keepdim=True), worst + side_slack_dn) if side_slack_dn else worst


def independent_side_proposals(observed, prior, cfg):
    """Fit one robust side-reference offset within each proposal block."""
    radius = cfg.get('reference_radius', 2)
    cap = cfg['analytic_cap_dn'] / 255
    if prior.shape[-1] < 2*radius+1 or prior.shape[-2] < 2:
        zero = torch.zeros_like(prior[..., :1, :])
        return zero, zero
    proposals = []
    blocks = zip(observed.chunk(2, dim=-2), prior.chunk(2, dim=-2), strict=True)
    for a, b in blocks:
        misfit, support = side_evidence(a, b, cfg['agreement_dn'], radius)
        residual = misfit.mean(-3, keepdim=True).masked_fill(~support, torch.nan)
        location = residual.nanmedian(-2, keepdim=True).values.nan_to_num(0.).clamp(-cap, cap)
        usable = support.float().mean(-2, keepdim=True) >= cfg['min_support']
        # Keep the learned proposal untouched where the analytic reference abstains.
        proposals.append(torch.where(usable, location, torch.nan))
    return tuple(proposals)


def crossfit_delta(observed, prior, half_deltas, cfg):
    """Choose the largest held-out-supported step on each column."""
    top, bottom = half_deltas
    radius = cfg.get('reference_radius', 2)
    slack = cfg.get('side_slack_dn', 0.)
    if prior.shape[-1] < 2*radius+1 or prior.shape[-2] < 2:
        return torch.zeros_like(top), torch.zeros_like(top, dtype=torch.bool)
    blocks = zip(observed.chunk(2, dim=-2), prior.chunk(2, dim=-2), strict=True)
    top_evidence, bottom_evidence = [side_evidence(a, b, cfg['agreement_dn'], radius) for a, b in blocks]
    top_support, bottom_support = [
        evidence[1].float().mean(-2, keepdim=True) >= cfg['min_support']
        for evidence in (top_evidence, bottom_evidence)
    ]
    supported = top_support & bottom_support & (top.sign() == bottom.sign())
    accepted = torch.zeros_like(top, dtype=torch.bool)
    applied = torch.zeros_like(top)
    for scale in cfg.get('step_scales', (1.,)):
        scaled_top, scaled_bottom = top*scale, bottom*scale
        close = (scaled_top-scaled_bottom).abs() * 255 <= cfg['proposal_agreement_dn']
        delta = (scaled_top+scaled_bottom)*.5
        gain = torch.minimum(minimum_side_gain(bottom_evidence, scaled_top, slack),
                             minimum_side_gain(top_evidence, scaled_bottom, slack))
        gain = torch.minimum(gain, minimum_side_gain(top_evidence, delta, slack))
        gain = torch.minimum(gain, minimum_side_gain(bottom_evidence, delta, slack))
        take = ~accepted & supported & close & (gain >= cfg['min_gain_dn'])
        applied = torch.where(take, delta, applied)
        accepted |= take
    return applied, accepted
