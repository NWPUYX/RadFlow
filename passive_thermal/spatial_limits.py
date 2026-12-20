"""Development-only quality bounds under fixed pixels and bounded movement."""

import torch
from torch.nn import functional as F


def allowed_range(prior, support, cap):
    movement = support.to(prior.dtype)*cap
    return ((prior-movement).clamp(0,1), (prior+movement).clamp(0,1))


def preserve_column_levels(proposal, reference, base, support, cap, level_fraction, *,
                           target_sum=None, compliance=None):
    """Keep the reference column level within the original pixel bounds."""
    lower, upper = allowed_range(base.clamp(0,1),support,cap)
    anchor = reference.clamp(0,1)
    delta = ((proposal-anchor)*support).double()
    lo = (lower-anchor).double()*support
    hi = (upper-anchor).double()*support
    scale = 1. if compliance is None else compliance.double()
    explicit_target = target_sum is not None
    if target_sum is None:
        target_sum = delta.sum(dim=-2,keepdim=True)*level_fraction
    target = target_sum.double().clamp(min=lo.sum(dim=-2,keepdim=True),max=hi.sum(dim=-2,keepdim=True))
    with torch.no_grad():
        left = ((delta-hi)/scale).amin(dim=-2,keepdim=True)
        right = ((delta-lo)/scale).amax(dim=-2,keepdim=True)
        for _ in range(22):
            middle = (left+right)*.5
            excess = (delta-middle*scale).clamp(min=lo,max=hi).sum(dim=-2,keepdim=True)>target
            left = torch.where(excess,middle,left)
            right = torch.where(excess,right,middle)
        projected = delta-(left+right)*.5*scale
        at_lower = projected<=lo
        at_upper = projected>=hi
        interior = ~(at_lower|at_upper)
    boundary = torch.where(at_lower,lo,torch.where(at_upper,hi,0.))
    shift = ((delta*interior).sum(dim=-2,keepdim=True)+boundary.sum(dim=-2,keepdim=True)-target)
    shift = shift/(interior*scale).sum(dim=-2,keepdim=True).clamp_min(1e-12)
    update = torch.where(interior,(delta-shift*scale).clamp(min=lo,max=hi),boundary)
    changed = (proposal!=reference).any(dim=-2,keepdim=True) | (target!=0)
    restored = (anchor.double()+update).to(reference.dtype)
    if explicit_target:
        # Give a zero-initialized moment predictor the derivative of the feasible projection.
        identity = reference.detach()+(restored-restored.detach())
        return torch.where(support,torch.where(changed,restored,identity),reference)
    return torch.where(support&changed,restored,reference)


def ssim_upper_bound(clean, prior, support, lower, upper, kernel):
    """Bound each SSIM window by separating fixed residual variance from free values."""
    clean, prior, lower, upper, kernel = (tensor.double() for tensor in (clean,prior,lower,upper,kernel))
    kernel = kernel/kernel.sum()
    horizontal = kernel.sum(-2, keepdim=True)
    vertical = kernel.sum(-1, keepdim=True)

    def mean(value):
        return F.conv2d(F.conv2d(value,horizontal,padding=(0,5)),vertical,padding=(5,0))

    mu_clean = mean(clean)
    mu_low, mu_high = mean(lower), mean(upper)
    dc_error = (mu_clean-mu_high).clamp_min(0)+(mu_low-mu_clean).clamp_min(0)
    luminance = 1-dc_error.square()/(mu_clean.square()+mu_high.square()+.01**2)

    fixed = (prior-clean)*~support
    fixed_weight = 1-mean(support.to(clean.dtype))
    fixed_variance = (mean(fixed.square())-mean(fixed).square()/fixed_weight.clamp_min(1e-7)).clamp_min(0)
    scene_variance = (mean(clean.square())-mu_clean.square()).clamp_min(0)
    base_variance = (mean(prior.square())-mean(prior).square()).clamp_min(0)
    radius = torch.maximum(prior-lower,upper-prior)
    variance_limit = (base_variance.sqrt()+mean(radius.square()).clamp_min(0).sqrt()).square().clamp(max=.25)
    structure = (1-fixed_variance/(scene_variance+variance_limit+.03**2)).clamp_min(0)
    return (luminance*structure+1e-10).clamp(max=1).mean()


def maximize_window_ssim(clean, lower, upper, kernel, factors, *, steps=25, project=None):
    """Return a feasible truth-assisted point under the requested projection."""
    if project is None:
        def project(value):
            return value.clamp(min=lower,max=upper)
    initial = project(clean)
    cudnn = torch.backends.cudnn
    with torch.enable_grad(), cudnn.flags(enabled=cudnn.enabled,benchmark=cudnn.benchmark,
                                        deterministic=cudnn.deterministic,allow_tf32=False):
        candidate = initial.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam((candidate,),lr=.003)
        best, highest = initial, -1.
        for _ in range(steps):
            a, b = factors(candidate,clean,kernel)
            score = (a*b).mean()
            if score.detach().item() > highest:
                highest, best = score.detach().item(), candidate.detach().clone()
            optimizer.zero_grad(set_to_none=True)
            (-score).backward()
            optimizer.step()
            with torch.no_grad():
                candidate.copy_(project(candidate))
        return best


@torch.no_grad()
def fixed_column_quality_oracle(clean, reference, base, support, cap, kernel, factors):
    """Measure structure recoverable with the existing column levels and pixel limits."""
    def project(image):
        return preserve_column_levels(image,reference,base,support,cap,0.)

    lower, upper = allowed_range(base,support,cap)
    squared_fit = project(clean)
    structural_fit = maximize_window_ssim(clean,lower,upper,kernel,factors,steps=12,project=project)
    initial_error = (reference.clamp(0,1)-clean).square().mean()
    best = reference
    highest = torch.mul(*factors(reference.clamp(0,1),clean,kernel)).mean()
    for candidate in (squared_fit,structural_fit,torch.lerp(squared_fit,structural_fit,.5)):
        legal_mse = (candidate.clamp(0,1)-clean).square().mean() <= initial_error
        similarity = torch.mul(*factors(candidate.clamp(0,1),clean,kernel)).mean()
        better = legal_mse & (similarity>highest)
        best = torch.where(better,candidate,best)
        highest = torch.where(better,similarity,highest)
    return best


@torch.no_grad()
def structural_opportunity(base, feasible, clean, kernel, factors):
    """Weight training windows by the improvement their pixel permissions allow."""
    before = torch.mul(*factors(base,clean,kernel))
    attainable = torch.mul(*factors(feasible,clean,kernel))
    opportunity = (attainable-before).clamp_min(0)
    typical = opportunity.mean(dim=(-2,-1),keepdim=True).clamp_min(.001)
    window_weight = 1+3*(opportunity/(3*typical)).tanh()
    pixel_weight = F.avg_pool2d(window_weight,11,stride=1,padding=5,count_include_pad=False)
    return window_weight,pixel_weight


def structural_window_attribution(clean, prior, support, proposals, kernel, factors):
    """Attribute SSIM gains in windows with different amounts of protected area."""
    kernel = kernel.double()/kernel.double().sum()
    target = clean.double()
    baseline = torch.mul(*factors(prior.double(),target,kernel))
    footprint = F.conv2d(torch.ones_like(target),kernel,padding=5).clamp_min(1e-10)
    protected = F.conv2d((~support).double(),kernel,padding=5)/footprint
    regions = {'mostly_free':protected < .05, 'interface':(protected >= .05) & (protected < .65),
               'mostly_protected':protected >= .65}
    result = {}
    for key, candidate in proposals.items():
        improvement = torch.mul(*factors(candidate.double(),target,kernel))-baseline
        result[key] = {name:(int(mask.sum()),float(improvement.masked_fill(~mask,0).sum()))
                       for name,mask in regions.items()}
    return result


def paired_difference_limits(first, second, common, cap):
    """Compute least achievable level and detail disagreement in common support."""
    low_a, high_a = allowed_range(first,common,cap)
    low_b, high_b = allowed_range(second,common,cap)
    lower, upper = ((low_a-high_b)*255).double(), ((high_a-low_b)*255).double()
    count = common.sum(dim=-2,keepdim=True)
    eligible = count >= .25*common.size(-2)
    mean_low = (lower*common).sum(dim=-2,keepdim=True)/count.clamp_min(1)
    mean_high = (upper*common).sum(dim=-2,keepdim=True)/count.clamp_min(1)
    level_gap = mean_low.clamp_min(0) + (-mean_high).clamp_min(0)
    left = torch.full_like(mean_low,-255.)
    right = torch.full_like(mean_high,255.)
    for _ in range(22):
        middle = (left+right)*.5
        displacement = (middle-middle.clamp(min=lower,max=upper))*common
        positive = displacement.sum(dim=-2,keepdim=True)>0
        left = torch.where(positive,left,middle)
        right = torch.where(positive,middle,right)
    center = (left+right)*.5
    detail_gap = (center-center.clamp(min=lower,max=upper))*common
    return (int(eligible.sum()),int(common.sum()),int(((mean_low>0)|(mean_high<0)).logical_and(eligible).sum()),
            int((((lower>0)|(upper<0)) & common).sum()), float((level_gap.square()*eligible).sum()),
            float(detail_gap.square().sum()))


def measured_pair_difference(first, second, common):
    difference = ((first-second)*255).double()
    count = common.sum(dim=-2,keepdim=True)
    level = (difference*common).sum(dim=-2,keepdim=True)/count.clamp_min(1)
    eligible = count >= .25*common.size(-2)
    return float((level.square()*eligible).sum()),float(((difference-level).square()*common).sum())
