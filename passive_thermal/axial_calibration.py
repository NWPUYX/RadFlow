"""Estimate a centered detector readout from row-band and cross-column context."""

import torch
from torch import nn
from torch.nn import functional as F

from .native_gain_calibration import band_moments


class AxialCalibration(nn.Module):
    def __init__(self, width, bands):
        super().__init__()
        self.bands = bands
        self.embed = nn.Sequential(nn.Linear(14,width),nn.GELU(),nn.Linear(width,width))
        self.row_attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.row_norm = nn.LayerNorm(width)
        self.local_columns = nn.Conv1d(width,width,7,padding=3,groups=width)
        self.column_attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.column_norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, raw, prior, gain, offset, active):
        bands, availability = [], []
        inputs = (raw,prior,active)
        for sensor,scene,mask in zip(*(value.tensor_split(self.bands,dim=-2) for value in inputs),strict=True):
            count = mask.sum(dim=-2)
            valid_count = count.clamp_min(1)
            residual = (sensor+.5/255)/gain-offset-scene
            residual_mean = (residual*mask).sum(dim=-2)/valid_count
            coverage = count/mask.size(-2)
            brightness = (scene*mask).sum(dim=-2)/valid_count
            residual_spread = (((residual-residual_mean.unsqueeze(-2)).square()*mask).sum(dim=-2)/valid_count+1e-8).sqrt()
            moments = band_moments(sensor,scene,mask)
            gradient_mask = mask[...,1:,:] & mask[...,:-1,:]
            gradients = band_moments(sensor.diff(dim=-2),scene.diff(dim=-2),gradient_mask)
            features = torch.cat((coverage,brightness,residual_mean*12,residual_spread*12,*moments,*gradients),dim=1)
            bands.append(features.transpose(1,2))
            availability.append(coverage.transpose(1,2))
        tokens = torch.stack(bands,dim=-2)
        weights = torch.stack(availability,dim=-2)
        batch,columns,_,_ = tokens.shape
        row_tokens = self.embed(tokens).reshape(batch*columns,self.bands,-1)
        row_update = self.row_attention(row_tokens,row_tokens,row_tokens,need_weights=False)[0]
        row_tokens = self.row_norm(row_tokens+row_update).reshape(batch,columns,self.bands,-1)
        column_tokens = (row_tokens*weights).sum(dim=-2)/weights.sum(dim=-2).clamp_min(1e-4)
        mixed = column_tokens + F.gelu(self.local_columns(column_tokens.transpose(1,2))).transpose(1,2)
        across = self.column_attention(mixed,mixed,mixed,need_weights=False)[0]
        adjustment = self.readout(self.column_norm(mixed+across)).tanh().transpose(1,2).unsqueeze(-2)
        return adjustment[:,:1]*.10,adjustment[:,1:]*12/255.
