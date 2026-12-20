"""Predict a scene column from a masked image with spatial context and uncertainty."""

import torch
from torch import nn
from torch.nn import functional as F

from .native_detail import block, vertical_average
from .native_gain_calibration import blind_side_means
from .registered_columns import vertical_patch_statistics


class BlindContextReference(nn.Module):
    def __init__(self, width, *, invariant_geometry=False):
        super().__init__()
        self.invariant_geometry = invariant_geometry
        self.stem = nn.Sequential(nn.Conv2d(8 if invariant_geometry else 5,width,3,padding=1),nn.GELU(),block(width))
        self.middle = nn.Sequential(block(width),block(width,2))
        self.deep = nn.Sequential(block(width,2),block(width,4),block(width,2))
        self.output = nn.Conv2d(3*width,2,3,padding=1)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor([0.,-1.]))

    @staticmethod
    def withheld(observed, phase):
        column = torch.arange(observed.size(-1),device=observed.device)
        return (column.remainder(4) == phase).view(1,1,1,-1)

    def forward(self, observed, phase, *, geometry=True):
        hidden = self.withheld(observed, phase)
        measured = ~hidden & (observed > 1/255) & (observed < 254/255)
        sides = blind_side_means(observed, measured, radius=5)
        left, left_ok = sides[0]
        right, right_ok = sides[1]
        coarse = (left*left_ok+right*right_ok)/(left_ok.float()+right_ok).clamp_min(1)
        seeded = torch.where(left_ok|right_ok, coarse, .5)
        values = torch.cat((observed*measured,measured,seeded,left_ok,right_ok),dim=1)
        if self.invariant_geometry:
            extras = observed.new_zeros((observed.size(0),3,*observed.shape[-2:]))
            if geometry:
                descriptor, _, available = vertical_patch_statistics(observed)
                available = available & hidden
                extras = torch.cat((descriptor[:,4:5],descriptor[:,5:6]-descriptor[:,3:4],available),dim=1)*available
            values = torch.cat((values,extras),dim=1)
        fine = self.stem(F.avg_pool2d(values,(2,1),stride=(2,1),ceil_mode=True))
        middle = self.middle(F.avg_pool2d(fine,2,ceil_mode=True))
        deep = self.deep(F.avg_pool2d(middle,2,ceil_mode=True))
        merged = torch.cat((fine,F.interpolate(middle,fine.shape[-2:],mode='bilinear',align_corners=False),
                            F.interpolate(deep,fine.shape[-2:],mode='bilinear',align_corners=False)),dim=1)
        output = F.interpolate(self.output(merged),observed.shape[-2:],mode='bilinear',align_corners=False)
        reference = (vertical_average(seeded,9) + .25*output[:,:1].tanh()).clamp(0,1)
        scale_dn = 1+24*output[:,1:].sigmoid()
        return reference, scale_dn

    @staticmethod
    def weighted_shift(wanted, sigma, valid):
        weights = valid/sigma.square()
        evidence = (wanted*weights)
        return evidence.sum(-2,keepdim=True)/weights.sum(-2,keepdim=True).clamp_min(1e-8), evidence

    def estimate_columns(self, observed, prior, support, *, confidence, geometry=True):
        """Average only predictions made without their source detector columns."""
        shape = observed[..., :1, :].shape
        shift = torch.zeros(shape,device=observed.device,dtype=observed.dtype)
        base = vertical_average(prior,9)
        valid = support & (observed > 1/255) & (observed < 254/255)
        for phase in range(4):
            reference, sigma = self(observed, phase, geometry=geometry)
            wanted = reference-base
            estimate, evidence = self.weighted_shift(wanted,sigma,valid)
            if confidence:
                level = (sigma*valid).sum(-2,keepdim=True)/valid.sum(-2,keepdim=True).clamp_min(1)
                first, second = (segment.sum(-2,keepdim=True) for segment in evidence.tensor_split(2,dim=-2))
                agree = (first * second) > 0
                estimate *= agree * ((12-level)/9).clamp(0,1)
            enough = valid.float().mean(-2,keepdim=True) >= .25
            shift = torch.where(self.withheld(observed, phase), estimate*enough, shift)
        return shift
