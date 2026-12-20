"""Use gain/offset-invariant texture correspondence to measure column level errors."""

import torch
from torch.nn import functional as F

from .column_graph import integrate_offsets


def vertical_patch_statistics(observed):
    radius = 4
    patches = F.pad(observed, (0, 0, radius, radius), mode='replicate').unfold(-2, 2*radius+1, 1)
    centered = patches - patches.mean(-1, keepdim=True)
    norm = centered.square().sum(-1, keepdim=True).sqrt()
    descriptor = (centered / norm.clamp_min(1e-8)).squeeze(1).movedim(-1, 1)
    rows = torch.arange(observed.size(-2), device=observed.device).view(1, 1, -1, 1)
    valid = ((norm.squeeze(-1) > 6/255) & ((patches > 1/255) & (patches < 254/255)).all(-1)
             & (rows >= radius) & (rows < observed.size(-2)-radius))
    return descriptor, norm.squeeze(-1), valid


def vertical_signature(observed):
    descriptor, _, valid = vertical_patch_statistics(observed)
    return descriptor, valid


def side_reference(descriptor, valid, base, distances, row_shifts):
    height, width = base.shape[-2:]
    y = torch.arange(height, device=base.device).view(1, 1, -1, 1)
    x = torch.arange(width, device=base.device).view(1, 1, 1, -1)
    total = torch.zeros_like(base)
    evidence = torch.zeros_like(base)
    for dx in distances:
        for dy in row_shifts:
            roll = (-dy, -dx)
            other = torch.roll(descriptor, roll, dims=(-2,-1))
            adjacent = torch.roll(base, roll, dims=(-2,-1))
            overlap = ((x+dx >= 0) & (x+dx < width) & (y+dy >= 0) & (y+dy < height))
            support = valid & torch.roll(valid, roll, dims=(-2,-1)) & overlap
            similarity = (descriptor*other).sum(1, keepdim=True).clamp(-1, 1)
            weight = ((similarity - .93 - .002*abs(dy)).clamp_min(0)/.07).square() * support
            difference = adjacent - base
            weight = weight / (1+(difference * (255/12)).square())
            total += weight * difference
            evidence += weight
    return total / evidence.clamp_min(1e-8), evidence


@torch.no_grad()
def registered_column_offset(observed, base, row_shifts):
    """Reuse local structure on both sides, then pool agreement across row bands."""
    descriptor, valid = vertical_signature(observed)
    left, left_mass = side_reference(descriptor, valid, base, (-1, -3, -6), row_shifts)
    right, right_mass = side_reference(descriptor, valid, base, (1, 3, 6), row_shifts)
    same = (left * right > 0) & ((left-right).abs() < 3/255)
    weight = torch.minimum(left_mass, right_mass).clamp(max=1) * same
    midpoint = (left+right) * .5
    summaries, present = [], []
    for vote, confidence in zip(midpoint.tensor_split(4, dim=-2), weight.tensor_split(4, dim=-2), strict=True):
        mass = confidence.sum(dim=-2, keepdim=True)
        summaries.append((vote*confidence).sum(dim=-2, keepdim=True)/mass.clamp_min(1e-8))
        present.append(mass >= max(2, .05*confidence.size(-2)))
    values = torch.cat(summaries, dim=-2)
    available = torch.cat(present, dim=-2)
    center = values.masked_fill(~available, float('nan')).nanmedian(dim=-2, keepdim=True).values.nan_to_num()
    agreeing = (values * center > 0) & ((values-center).abs() < 2/255) & available
    return torch.where(agreeing.sum(dim=-2, keepdim=True) >= 2, center, 0.)


def gain_edge(descriptor, log_energy, valid, hop, row_shifts):
    rows = torch.arange(valid.size(-2),device=valid.device).view(1,1,-1,1)
    left = descriptor[..., :-hop]
    energy = log_energy[..., :-hop]
    total, mass = torch.zeros_like(energy), torch.zeros_like(energy)
    for shift in row_shifts:
        right = descriptor[..., hop:].roll(-shift,dims=-2)
        available = valid[..., :-hop] & valid[..., hop:].roll(-shift,dims=-2)
        available &= (rows+shift >= 0) & (rows+shift < valid.size(-2))
        correlation = (left*right).sum(dim=1,keepdim=True).clamp(-1,1)
        ratio = log_energy[..., hop:].roll(-shift,dims=-2)-energy
        weight = ((correlation-.96-.002*abs(shift)).clamp_min(0)/.04).square()*available
        weight = weight / (1 + (ratio/.22).square())
        total += weight*ratio.clamp(-.35,.35)
        mass += weight
    return consistent_relative(total,mass,.045)


def consistent_relative(total, mass, tolerance):
    ratios, weights = [], []
    for votes, evidence in zip(total.tensor_split(4, dim=-2), mass.tensor_split(4, dim=-2), strict=True):
        count = evidence.sum(dim=-2)
        ratios.append(votes.sum(dim=-2)/count.clamp_min(1e-8))
        weights.append((count/evidence.size(-2)).clamp(max=1))
    levels = torch.stack(ratios, dim=-2)
    strength = torch.stack(weights, dim=-2)
    available = strength >= .035
    middle = levels.masked_fill(~available, float('nan')).nanmedian(dim=-2,keepdim=True).values.nan_to_num()
    consistent = ((levels-middle).abs() <= tolerance) & available
    support = consistent.sum(dim=-2) >= 2
    strength = (strength*consistent).mean(dim=-2)*support
    return middle.squeeze(-2), strength


@torch.no_grad()
def registered_column_gain(observed, prior_gain, row_shifts):
    """Integrate differences of log contrast over aligned neighboring columns."""
    descriptor, energy, valid = vertical_patch_statistics(observed)
    log_energy = energy.clamp_min(1e-8).log()
    edges = [(hop, *gain_edge(descriptor, log_energy, valid, hop, row_shifts)) for hop in (1, 3, 6)
             if hop < observed.size(-1)]
    unary = prior_gain.log().squeeze(-2)
    result = integrate_offsets(unary, edges, steps=12, anchor=.20, limit=.30)
    evidence = torch.zeros_like(unary, dtype=torch.bool)
    for hop, _, strength in edges:
        evidence |= F.pad(strength > 0,(0,hop)) | F.pad(strength > 0,(hop,0))
    gain = torch.where(evidence, result.exp(), prior_gain.squeeze(-2)).unsqueeze(-2)
    return gain, evidence.unsqueeze(-2)


def offset_edge(descriptor, residual, valid, hop, row_shifts):
    rows = torch.arange(valid.size(-2),device=valid.device).view(1,1,-1,1)
    left = descriptor[..., :-hop]
    first = residual[..., :-hop]
    total, mass = torch.zeros_like(first),torch.zeros_like(first)
    for shift in row_shifts:
        other = descriptor[..., hop:].roll(-shift,dims=-2)
        available = valid[..., :-hop] & valid[..., hop:].roll(-shift,dims=-2)
        available &= (rows+shift >= 0) & (rows+shift < valid.size(-2))
        correlation = (left*other).sum(dim=1,keepdim=True).clamp(-1,1)
        difference = residual[..., hop:].roll(-shift,dims=-2)-first
        weights = ((correlation-.95-.002*abs(shift)).clamp_min(0)/.05).square()*available
        weights = weights/(1+(difference*(255/8)).square())
        total += weights*difference.clamp(-18/255,18/255)
        mass += weights
    return consistent_relative(total,mass,2/255)


@torch.no_grad()
def registered_offset_update(observed, decoded, prior, offset, row_shifts, cap):
    """Solve only the correction to the calibrated offset, fixing its absolute gauge."""
    descriptor, valid = vertical_signature(observed)
    residual = decoded-prior-offset
    edges = [(hop,*offset_edge(descriptor,residual,valid,hop,row_shifts)) for hop in (1,3,6)
             if hop < observed.size(-1)]
    unary = torch.zeros_like(offset.squeeze(-2))
    correction = integrate_offsets(unary,edges,steps=16,anchor=.25,limit=cap)
    used = torch.zeros_like(unary,dtype=torch.bool)
    for hop,_,strength in edges:
        used |= F.pad(strength > 0,(0,hop)) | F.pad(strength > 0,(hop,0))
    return correction.unsqueeze(-2),used.unsqueeze(-2)
