"""Reconcile radiance and measured gradients with fixed protected pixels."""

import torch
from torch import nn
from torch.nn.functional import avg_pool2d, interpolate, pad

from .native_detail import block, vertical_average


class HorizontalGuidance(nn.Module):
    def __init__(self, width, *, column_guidance=False):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(10,width,3,padding=1),nn.GELU(),block(width),
                                      block(width,2),block(width,4),block(width,2))
        self.output = nn.Conv2d(width,1,3,padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if column_guidance:
            self.level_head = nn.Sequential(nn.Conv1d(4*width,width,1),nn.GELU(),
                                            nn.Conv1d(width,width,5,padding=8,dilation=4),nn.GELU(),
                                            nn.Conv1d(width,width,5,padding=32,dilation=16),nn.GELU(),
                                            nn.Conv1d(width,1,1))
            nn.init.zeros_(self.level_head[-1].weight)
            nn.init.zeros_(self.level_head[-1].bias)

    def enable_scene_context(self, width):
        self.scene_context = nn.Sequential(nn.Conv2d(6,width,3,padding=1),nn.GELU(),
                                           block(width,1),block(width,3),block(width,7),nn.Conv2d(width,width,1))
        nn.init.zeros_(self.scene_context[-1].weight)
        nn.init.zeros_(self.scene_context[-1].bias)

    def enable_vertical_residual(self, width):
        self.vertical_residual = nn.Sequential(block(width,2),nn.Conv2d(width,1,3,padding=1))
        nn.init.zeros_(self.vertical_residual[-1].weight)
        nn.init.zeros_(self.vertical_residual[-1].bias)

    def forward(self, raw, base, decoded, bias, support, cap, *, with_level=False, use_context=True,
                with_vertical=False):
        interior = (raw > 1/255) & (raw < 254/255)
        features = torch.cat((raw,base,decoded.clamp(0,1),bias.clamp(0,1),support,interior,
                              pad(base.diff(dim=-1),(0,1))*12,pad(decoded.diff(dim=-1),(0,1))*12,
                              pad(base.diff(dim=-2),(0,0,0,1))*12,pad(decoded.diff(dim=-2),(0,0,0,1))*12),dim=1)
        field = self.features(features)
        if use_context and hasattr(self,'scene_context'):
            count = interior.sum(dim=-2,keepdim=True).clamp_min(1)
            decoded_center = (decoded-(decoded*interior).sum(dim=-2,keepdim=True)/count)*interior
            base_center = (base-(base*interior).sum(dim=-2,keepdim=True)/count)*interior
            scene_inputs = torch.cat((base,decoded_center,base_center,decoded_center-base_center,support,interior),dim=1)
            coarse = self.scene_context(avg_pool2d(scene_inputs,4,stride=4,ceil_mode=True,count_include_pad=False))
            field = field+interpolate(coarse,size=field.shape[-2:],mode='bilinear',align_corners=False)
        edge = self.output(field)[...,:-1].tanh()*(2*cap)
        if not with_level:
            return edge
        bands = [part.mean(dim=-2) for part in field.tensor_split(4,dim=-2)]
        level = self.level_head(torch.cat(bands,dim=1)).tanh().unsqueeze(-2)*cap
        if with_vertical:
            vertical = self.vertical_residual(field)[...,:-1,:].tanh()*cap
            return edge,level,vertical
        return edge,level


class SpatialScreenAdapter(nn.Module):
    """Predict a spatially varying radiometric anchor before the guarded solve."""

    def __init__(self,width):
        super().__init__()
        self.near = nn.Sequential(nn.Conv2d(10,width,3,padding=1),nn.GELU(),block(width,1),block(width,2))
        self.far = nn.Sequential(block(width,1),block(width,3),block(width,4))
        self.change = nn.Conv2d(2*width,1,3,padding=1)
        nn.init.zeros_(self.change.weight)
        nn.init.zeros_(self.change.bias)

    def forward(self, raw, base, decoded, bias, support, anchor, cap):
        dark = raw <= 1/255
        bright = raw >= 254/255
        measured = ~(dark | bright)
        physical = ((decoded-base)/cap).clamp(-4,4)*measured
        horizontal = pad(base.diff(dim=-1),(0,1))*12
        vertical = pad(base.diff(dim=-2),(0,0,0,1))*12
        cues = torch.cat((base,bias.clamp(0,1),physical,(anchor-base)/cap,vertical_average(physical,13),
                          support,dark,bright,horizontal,vertical),dim=1)
        fine = self.near(cues)
        coarse = self.far(avg_pool2d(fine,4,stride=4,ceil_mode=True,count_include_pad=False))
        coarse = interpolate(coarse,size=fine.shape[-2:],mode='bilinear',align_corners=False)
        residual = self.change(torch.cat((fine,coarse),dim=1)).tanh()*(2*cap)
        return torch.where(support,anchor+residual,anchor)


def reconcile_horizontal_observations(raw, base, gain, support, target, cap, fraction):
    """Recover the row variation of horizontal scene gradients from native measurements."""
    usable = support & (raw > 1/255) & (raw < 254/255)
    measured = usable[...,1:] & usable[...,:-1]
    count = measured.sum(dim=-2,keepdim=True)
    measured = measured & (count >= .25*raw.size(-2))
    decoded = (raw+.5/255)/gain
    mismatch = (decoded.diff(dim=-1)-base.diff(dim=-1)-target)*measured
    average = mismatch.sum(dim=-2,keepdim=True)/count.clamp_min(1)
    centered = (mismatch-average).clamp(-cap,cap)*measured
    centered = (centered-centered.sum(dim=-2,keepdim=True)/count.clamp_min(1))*measured
    # A single multiplier per edge column preserves its unknown zero-frequency term.
    room = (2*cap-torch.sign(centered)*target).clamp_min(0)
    allowed = torch.where(measured & (centered != 0),room/centered.abs().clamp_min(1e-8),torch.inf)
    step = allowed.amin(dim=-2,keepdim=True).clamp(max=fraction)
    return target+step*centered


def screened_update(anchor, support, lower, upper, horizontal, vertical, weight_x, weight_y, *,
                    screen, steps, fixed_point_at=None):
    """Projected Jacobi solution of a screened, spatially weighted gradient fit."""
    left, right = (0,1), (1,0)
    above, below = (0,0,0,1), (0,0,1,0)
    degree = screen+pad(weight_x,left)+pad(weight_x,right)+pad(weight_y,above)+pad(weight_y,below)
    flux_x,flux_y = weight_x*horizontal,weight_y*vertical
    source = screen*anchor + pad(flux_x,right)-pad(flux_x,left)+pad(flux_y,below)-pad(flux_y,above)

    def step(value):
        neighbors = (pad(weight_x*value[...,1:],left)+pad(weight_x*value[...,:-1],right)
                     + pad(weight_y*value[...,1:,:],above)+pad(weight_y*value[...,:-1,:],below))
        return (.30*value+.70*(source+neighbors)/degree).clamp(min=lower,max=upper)*support

    estimate = anchor.clamp(min=lower,max=upper)*support
    for _ in range(steps):
        estimate = step(estimate)
    if fixed_point_at is None:
        return estimate
    feasible = fixed_point_at.clamp(min=lower,max=upper)*support
    return estimate,step(feasible)-feasible


def reconcile_native_gradients(observed, prior, support, gain, data_proposal, cap, *, horizontal, interface,
                               horizontal_target=None, fixed_point_at=None, vertical_adjustment=None,
                               local_vertical_limits=False):
    """Use gain-adjusted row differences; anchor across detector columns."""
    anchor = data_proposal-prior
    valid = (observed > 1/255) & (observed < 254/255)
    measured = valid[...,1:,:] & valid[...,:-1,:]
    touches_y = support[...,1:,:] | support[...,:-1,:]
    internal_x = support[...,1:] & support[...,:-1]
    touches_x = support[...,1:] | support[...,:-1]
    native_difference = observed.diff(dim=-2)/gain
    residual_y = native_difference-prior.diff(dim=-2)
    weight_y = (measured & touches_y)/(1+(residual_y*255/4).square())
    if vertical_adjustment is not None:
        residual_y = residual_y+vertical_adjustment
    residual_x = anchor.diff(dim=-1)*internal_x if horizontal_target is None else horizontal_target
    # Preserve the calibrated horizontal edge across the fixed boundary.
    weight_x = horizontal*(touches_x if interface else internal_x)
    lower = -prior.clamp(max=cap)
    upper = (1-prior).clamp(max=cap)
    if local_vertical_limits:
        pixel_lo,pixel_hi = lower*support,upper*support
        edge_lo = pixel_lo[...,1:,:]-pixel_hi[...,:-1,:]
        edge_hi = pixel_hi[...,1:,:]-pixel_lo[...,:-1,:]
        vertical = residual_y.clamp(min=edge_lo,max=edge_hi)
    else:
        vertical = residual_y.clamp(-cap,cap)
    return screened_update(anchor,support,lower,upper,residual_x,vertical,weight_x,weight_y,
                           screen=.6,steps=18,fixed_point_at=fixed_point_at)
