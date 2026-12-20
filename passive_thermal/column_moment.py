"""Estimate a column-level correction while keeping the frozen native detail."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_correction import window
from .native_gain_calibration import blind_side_means
from .scene_reference import long_columns
from .spatial_limits import allowed_range, preserve_column_levels


class ColumnMomentHead(nn.Module):
    def __init__(self, width, *, paired_probes=False):
        super().__init__()
        self.band = nn.Sequential(nn.Conv1d(18,width,1),nn.GELU(),nn.Conv1d(width,width,1))
        self.context = nn.Sequential(nn.Conv1d(width,width,7,padding=3),nn.GELU(),
                                     nn.Conv1d(width,width,5,padding=12,dilation=6),nn.GELU(),
                                     nn.Conv1d(width,width,5,padding=32,dilation=16),nn.GELU())
        self.amount = nn.Conv1d(width,1,1)
        nn.init.zeros_(self.amount.weight)
        nn.init.zeros_(self.amount.bias)
        if paired_probes:
            self.requires_grad_(False)
            self.paired = nn.Sequential(nn.Conv1d(8,width,1),nn.GELU(),nn.Conv1d(width,width,1))
            nn.init.zeros_(self.paired[-1].weight)
            nn.init.zeros_(self.paired[-1].bias)

    def forward(self, raw, prior, anchor, decoded, support, cap, *, require_consensus=False, paired_probes=False):
        usable = (raw>1/255)&(raw<254/255)
        active = support&usable
        anchor = anchor.clamp(0,1)
        neighbors = [value for radius in (5,15) for value in blind_side_means(anchor,usable,radius)]
        probes = [(decoded-anchor,active),(prior.clamp(0,1)-anchor,active)]
        probes.extend((value-anchor,available&active) for value,available in neighbors)
        row_bands = [tuple(zip(delta.tensor_split(4,dim=-2),mask.tensor_split(4,dim=-2),strict=True))
                     for delta,mask in probes]
        summaries,available = [],[]
        for current in zip(*row_bands,strict=True):
            measures = []
            for split,visible in current:
                count=visible.sum(dim=-2,keepdim=True).clamp_min(1)
                center=(split*visible).sum(dim=-2,keepdim=True)/count
                spread=(((split-center).square()*visible).sum(dim=-2,keepdim=True)/count+1e-8).sqrt()
                measures.extend((center.squeeze(-2)/cap,spread.squeeze(-2)/cap,
                                 visible.sum(dim=-2)/max(1,visible.size(-2))))
            coverage = measures[2]>=.25
            available.append(coverage)
            latent = self.band(torch.cat(measures,dim=1))
            if paired_probes:
                nearby = paired_side_measurements(*current[2:4],cap)
                farther = paired_side_measurements(*current[4:6],cap)
                latent = latent+self.paired(torch.cat((*nearby,*farther),dim=1))
            summaries.append(latent*coverage)
        summaries = torch.stack(summaries)
        available = torch.stack(available)

        def predict(evidence,validity):
            count = validity.sum(dim=0)
            pooled = evidence.sum(dim=0)/count.clamp_min(1)
            profile = self.amount(pooled+self.context(pooled)).tanh().unsqueeze(-2)*cap
            return profile,count.unsqueeze(-2)

        profile,count = predict(summaries,available)
        eligible = count>=2
        if not require_consensus:
            return profile,eligible
        odd,odd_count = predict(summaries[::2],available[::2])
        even,even_count = predict(summaries[1::2],available[1::2])
        agreement = (odd*even>0)&(profile*odd>0)&(odd_count>0)&(even_count>0)
        share = 2*torch.minimum(odd.abs(),even.abs())/(odd.abs()+even.abs()).clamp_min(1e-8)
        return profile*share*agreement,eligible&agreement


def paired_side_measurements(left_probe, right_probe, cap):
    """Pool agreement between disjoint neighboring columns before mixing rows."""
    left, left_valid = left_probe
    right, right_valid = right_probe
    weight = (left_valid&right_valid)/(1+((left-right)*255/3).square())
    mass = weight.sum(dim=-2,keepdim=True).clamp_min(1e-8)
    midpoint = (left+right)*(.5/cap)
    location = (midpoint*weight).sum(dim=-2,keepdim=True)/mass
    spread = (((midpoint-location).square()*weight).sum(dim=-2,keepdim=True)/mass+1e-8).sqrt()
    agrees = (weight*(left*right>0)).sum(dim=-2,keepdim=True)/mass
    coverage = weight.mean(dim=-2,keepdim=True)
    return tuple(value.squeeze(-2) for value in (location,spread,agrees,coverage))


def _balanced_moments(profile, mass, lower, upper, cap):
    """Project desired column sums with zero total image shift."""
    requested = profile.double()*mass
    with torch.no_grad():
        left = profile.double().amin(dim=-1,keepdim=True)-cap
        right = profile.double().amax(dim=-1,keepdim=True)+cap
        for _ in range(22):
            middle = (left+right)*.5
            positive = (requested-middle*mass).clamp(min=lower,max=upper).sum(dim=-1,keepdim=True)>0
            left,right = torch.where(positive,middle,left),torch.where(positive,right,middle)
        approximate = requested-(left+right)*.5*mass
        at_lower,at_upper = approximate<=lower,approximate>=upper
        free = ~(at_lower|at_upper)
    fixed = torch.where(at_lower,lower,torch.where(at_upper,upper,0.))
    bias = ((requested*free).sum(dim=-1,keepdim=True)+fixed.sum(dim=-1,keepdim=True))
    bias = bias/(mass*free).sum(dim=-1,keepdim=True).clamp_min(1)
    return torch.where(free,(requested-bias*mass).clamp(min=lower,max=upper),fixed)


def _short_moments(profile, mass, lower, upper, *, refine_bounds=False):
    """Remove low modes from actual column sums before enforcing their feasible bounds."""
    width = profile.size(-1)
    # Exclude columns that cannot move in both directions without clipping.
    available = (lower < -mass*1e-5)&(upper > mass*1e-5)&(mass > 0)
    mass = mass*available
    columns = torch.arange(width,device=profile.device,dtype=torch.float64)
    frequencies = torch.arange(1,width//32+1,device=profile.device,dtype=torch.float64)
    angle = 2*torch.pi*columns[:,None]*frequencies/width
    modes = torch.cat((torch.ones_like(columns[:,None]),angle.cos(),angle.sin()),dim=-1)
    with torch.no_grad():
        weighted_basis = modes*mass[...,None]
        gram_inverse = torch.linalg.pinv(modes.T@weighted_basis,hermitian=True)
    def remove_low(value):
        coefficients = gram_inverse@(value@modes).unsqueeze(-1)
        return value-(weighted_basis@coefficients).squeeze(-1)

    def stay_in_bounds(value):
        room = torch.where(value>0,upper,-lower)
        admissible = torch.where(available&(value!=0),room/value.abs().clamp_min(1e-15),torch.inf)
        return value*admissible.amin(dim=-1,keepdim=True).clamp(0,1)

    requested = profile.double()*mass
    original = stay_in_bounds(remove_low(requested))
    if not refine_bounds:
        return original

    # Dykstra's corrections let neighboring columns retain their feasible motion.
    # The final repair enforces exact low-mode closure at any iteration count.
    lower = lower*available
    upper = upper*available
    iterate = requested
    low_residual = torch.zeros_like(requested)
    box_residual = torch.zeros_like(requested)
    for _ in range(20):
        before_low = iterate+low_residual
        short = remove_low(before_low)
        low_residual = before_low-short
        before_box = short+box_residual
        iterate = before_box.clamp(min=lower,max=upper)
        box_residual = before_box-iterate
    refined = stay_in_bounds(remove_low(iterate))
    weight = mass.clamp_min(1).reciprocal()
    objective = lambda value: ((value-requested).square()*weight).sum(dim=-1,keepdim=True)
    return torch.where(objective(refined)<objective(original),refined,original)


@torch.no_grad()
def local_ssim_compliance(anchor, active):
    """Inverse diagonal curvature of local SSIM around the frozen reference."""
    image = anchor.clamp(0,1)
    kernel = window(image.device).to(image.dtype)
    mean = F.conv2d(image,kernel,padding=5)
    variance = (F.conv2d(image.square(),kernel,padding=5)-mean.square()).clamp_min(0)
    kernel_sq = kernel.square()
    luminance = F.conv2d((2*mean.square()+.01**2).reciprocal(),kernel_sq,padding=5)
    structure = F.conv2d((2*variance+.03**2).reciprocal(),kernel-kernel_sq,padding=5)
    compliance = (luminance+structure).clamp_min(1e-8).reciprocal()
    normal = (compliance*active).sum(dim=-2,keepdim=True)/active.sum(dim=-2,keepdim=True).clamp_min(1)
    return (compliance/normal.clamp_min(1e-8)).clamp(.125,8.)


@torch.no_grad()
def vertical_boundary_compliance(active, dtype):
    """Taper a column's correction near fixed pixels without introducing row bias."""
    movable = active.to(dtype)
    shape = movable
    strength = 2.
    # The image endpoints carry Neumann conditions. Interior protected pixels stay fixed.
    for _ in range(16):
        above = torch.cat((shape[..., :1, :],shape[..., :-1, :]),dim=-2)
        below = torch.cat((shape[..., 1:, :],shape[..., -1:, :]),dim=-2)
        shape = movable*(1+strength*(above+below))/(1+2*strength)
    return torch.where(active,shape,1.)


def apply_column_moment(anchor, base, support, profile, eligible, cap, strength, band, *, allocation='uniform'):
    """Apply the fitted column sums inside the original radiometric permissions."""
    mass = (support&eligible).sum(dim=-2,keepdim=True).double()
    if band in ('long','short'):
        low = long_columns(profile)
        profile = low if band == 'long' else profile-low
    active = support&eligible
    lo,hi = allowed_range(base.clamp(0,1),active,cap)
    physical = anchor.clamp(0,1)
    minimum = ((lo-physical)*active).double().sum(dim=-2,keepdim=True)
    maximum = ((hi-physical)*active).double().sum(dim=-2,keepdim=True)
    if band in ('short_exact','short_bounded'):
        target = _short_moments(profile*strength,mass,minimum,maximum,refine_bounds=band=='short_bounded')
    else:
        target = _balanced_moments(profile*strength,mass,minimum,maximum,cap)
    compliance = None
    if allocation == 'ssim':
        compliance = local_ssim_compliance(anchor,active)
    elif allocation == 'vertical_boundary':
        compliance = vertical_boundary_compliance(active,anchor.dtype)
    elif allocation != 'uniform':
        raise ValueError(f'Unknown column allocation: {allocation}')
    return preserve_column_levels(anchor,anchor,base,active,cap,0.,target_sum=target,compliance=compliance)


def masked_long_profile(profile, weight):
    """Fit a low-frequency cosine profile with missing or uncertain columns."""
    width = profile.size(-1)
    count = min(width-1,width//16)
    if count == 0:
        return torch.zeros_like(profile)
    centers = torch.arange(width,device=profile.device,dtype=torch.float64)+.5
    frequencies = torch.arange(1,count+1,device=profile.device,dtype=torch.float64)
    basis = (torch.pi*centers[:,None]*frequencies/width).cos()*(2/width)**.5
    weight = weight.double()
    measurements = profile.double()*weight
    gram = basis.T@(basis*weight[...,None])
    ridge = torch.eye(count,device=profile.device,dtype=torch.float64)*.001
    amplitude = torch.linalg.solve(gram+ridge,(measurements@basis).unsqueeze(-1)).squeeze(-1)
    return (amplitude@basis.T).to(profile.dtype)


def readable_column_bands(raw, support):
    visible = support&(raw>1/255)&(raw<254/255)
    available = [part.sum(dim=-2,keepdim=True)>=.25*max(1,part.size(-2)) for part in visible.tensor_split(4,dim=-2)]
    return visible,torch.stack(available).sum(dim=0)>=2


def sensor_column_profiles(raw, decoded, anchor, support):
    """Estimate the same supported row moment from measurement and fitted readout."""
    visible,eligible = readable_column_bands(raw,support)
    count = visible.sum(dim=-2,keepdim=True)
    evidence = count/visible.size(-2)*eligible
    def estimate(scene):
        difference = ((scene-anchor.clamp(0,1))*visible).sum(dim=-2,keepdim=True)/count.clamp_min(1)
        return masked_long_profile(difference,evidence)
    return estimate(raw+.5/255),estimate(decoded),eligible


def shared_signed_shift(first, second):
    """Use the smaller common shift when two estimates share a sign."""
    return torch.where(first*second>0,torch.sign(first)*torch.minimum(first.abs(),second.abs()),0.)


@torch.no_grad()
def supported_short_teacher(anchor, base, truth, support, eligible, cap, kernel, factors, ssim_weight):
    """Build a feasible short-wave target with both metrics checked on training truth."""
    origin = anchor.clamp(0,1)
    mass = (support&eligible).sum(dim=-2,keepdim=True)
    estimate = torch.zeros_like(mass,dtype=truth.dtype)

    def quality(image):
        bounded = image.clamp(0,1)
        error = ((bounded-truth)*255).square().mean(dim=(-2,-1),keepdim=True)
        ssim = torch.mul(*factors(bounded,truth,kernel)).mean(dim=(-2,-1),keepdim=True)
        return error,ssim

    with torch.enable_grad():
        estimate.requires_grad_(True)
        output = apply_column_moment(anchor,base,support,estimate,eligible,cap,.5,'short_exact')
        error,ssim = quality(output)
        gradient = torch.autograd.grad((error-ssim_weight*ssim).sum(),estimate)[0]
    curvature = (.5*255**2*mass/truth.shape[-2]/truth.shape[-1]).clamp_min(1e-5)
    direction = (-gradient/curvature).clamp(-cap,cap)
    best = origin
    baseline_mse,best_ssim = quality(origin)
    for step in (.25,.5,1.):
        candidate = apply_column_moment(anchor,base,support,direction*step,eligible,cap,.5,'short_exact')
        mse,ssim = quality(candidate)
        accept = (mse<=baseline_mse)&(ssim>best_ssim)
        best = torch.where(accept,candidate.clamp(0,1),best)
        best_ssim = torch.where(accept,ssim,best_ssim)
    return best
