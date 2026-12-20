"""Learn a clean-image prior with known pixel and column Gaussian covariance."""

import torch
from torch import nn
from torch.nn import functional as F

from .native_detail import block, vertical_average


class CleanScenePrior(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6,width,3,padding=1),nn.GELU(),block(width))
        self.context = nn.Sequential(block(width,2),block(width,4),block(width,2))
        self.output = nn.Conv2d(2*width,1,3,padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,image,pixel_dn,column_dn):
        mean = image.mean(dim=-2,keepdim=True)
        local = F.avg_pool2d(F.pad(mean,(4,4,0,0),mode='replicate'),(1,9),stride=1)
        features = torch.cat((image,vertical_average(image,9),mean.expand_as(image),
                              ((mean-local)*8).expand_as(image),
                              torch.ones_like(image)*pixel_dn/6.,torch.ones_like(image)*column_dn/6.),dim=1)
        fine = self.stem(features)
        context = self.context(F.avg_pool2d(fine,2,ceil_mode=True))
        context = F.interpolate(context,fine.shape[-2:],mode='bilinear',align_corners=False)
        residual = self.output(torch.cat((fine,context),dim=1)).tanh()*.12
        return image+residual
