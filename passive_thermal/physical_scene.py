"""Observation-only sensor inversion with a censor-aware scene estimate."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_mean import independent_sides
from .native_detail import block, zero_level_box
from .observation_reference import raw_sensor_view, resize_like
from .scene_reference import long_columns


class PhysicalScene(nn.Module):
    def __init__(self, width, *, analytical_start=False):
        super().__init__()
        self.analytical_start = analytical_start
        self.bands = nn.Sequential(nn.Conv2d(8,width,3,padding=1),nn.GELU(),block(width),block(width,2))
        self.profile = nn.Sequential(nn.Conv1d(2*width,2*width,5,padding=2),nn.GELU(),
                                     nn.Conv1d(2*width,width,5,padding=8,dilation=4),nn.GELU(),
                                     nn.Conv1d(width,2,5,padding=2))
        self.encoder = nn.Sequential(nn.Conv2d(10,width,3,padding=1),nn.GELU(),block(width),block(width,2))
        self.middle = nn.Sequential(block(width),block(width,2),block(width,3))
        self.coarse = nn.Sequential(block(width,2),block(width,3),block(width,5))
        self.fuse = nn.Sequential(nn.Conv2d(3*width,width,3,padding=1),nn.GELU(),block(width),nn.Conv2d(width,1,3,padding=1))
        self.detail = nn.Sequential(nn.Conv2d(6,width//2,3,padding=1),nn.GELU(),block(width//2),nn.Conv2d(width//2,1,3,padding=1))
        for last in (self.profile[-1],self.fuse[-1],self.detail[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, observed):
        raw = observed
        low, high = (raw <= 1/255).float(), (raw >= 254/255).float()
        safe = 1 - low - high
        centered = raw - raw.mean(-2, keepdim=True)
        dy = F.pad(raw.diff(dim=-2),(0,0,1,0))
        bands = lambda value:F.avg_pool2d(value,(8,1),stride=(8,1))
        level = bands(raw)
        left,right = independent_sides(level,5)
        cues = torch.cat((level,bands(centered),bands(dy.abs())*8,bands(dy)*6,
                          (level-left)*5,(level-right)*5,bands(low),bands(high)),1)
        evidence = self.bands(cues)
        profile = self.profile(torch.cat((evidence.mean(-2),evidence.amax(-2)),1)).unsqueeze(-2).tanh()
        bias, gain = profile[:,:1]*.32, profile[:,1:]*.45
        if self.analytical_start:
            _, initial_bias, initial_gain = raw_sensor_view(level, 8, True)
            bias = (initial_bias + profile[:,:1]*.15).clamp(-.36,.36)
            gain = (.45*(initial_gain-1) + profile[:,1:]*.32).clamp(-.45,.45)
        affine = (raw-bias)/(1+gain)
        candidate = affine.clamp(0,1)
        left,right = independent_sides(candidate,5)
        packet = torch.cat((candidate,raw,centered,low,high,dy*8,safe,
                            (candidate-left)*6,(candidate-right)*6,(left-right).abs()*4),1)
        local = self.encoder(F.avg_pool2d(packet,2))
        middle = self.middle(F.avg_pool2d(local,2))
        coarse = self.coarse(F.avg_pool2d(middle,2))
        spatial = self.fuse(torch.cat((local,resize_like(middle,local),resize_like(coarse,local)),1)).tanh()
        fine = self.detail(torch.cat((candidate,raw,low,high,dy*8,resize_like(spatial,raw)),1)).tanh()
        scene = (affine + .23*resize_like(spatial,raw) + .06*fine).clamp(0,1)
        return scene, affine, bias, gain


class InversionRefinement(nn.Module):
    def __init__(self,cfg,parent,parent_option):
        super().__init__()
        self.cfg = cfg
        self.parent = parent.eval().requires_grad_(False)
        self.parent_option = parent_option
        self.inversion = PhysicalScene(cfg['physical_width'], analytical_start=cfg.get('analytical_start',False))
        self.to(cfg['device'])

    def train(self,mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @torch.no_grad()
    def prepared(self, observed, bias):
        prior,active,support = self.parent.prepared(observed,bias)
        frozen = self.parent(observed,bias,prior,support,self.parent_option['strength'],self.parent_option['kind'])
        return frozen,active,support

    def forward(self,observed,bias,prior,support,strength,kind='physical'):
        if strength == 0:
            return prior
        base = prior.clamp(0,1)
        scene, affine, *_ = self.inversion(observed)
        if kind == 'affine_only':
            scene = affine.clamp(0,1)
        elif kind == 'physical_reflect':
            mirrored = self.inversion(observed.flip((-1,)))[0].flip((-1,))
            scene = (scene+mirrored)*.5
        difference = scene-base
        level = difference.mean(-2,keepdim=True)
        ac = difference-level
        if kind == 'physical_agree':
            sensor = affine.clamp(0,1)-base
            sensor_level = sensor.mean(-2,keepdim=True)
            level = torch.where(level*sensor_level > 0,level.sign()*torch.minimum(level.abs(),sensor_level.abs()),0.)
            sensor_ac = sensor-sensor_level
            agrees = ac*sensor_ac > 0
            interior = (observed > 1/255) & (observed < 254/255)
            ac = torch.where(interior,torch.where(agrees,ac.sign()*torch.minimum(ac.abs(),sensor_ac.abs()),0.),ac*.25)
        long = long_columns(level)
        level = long + self.cfg.get('short_level_scale',.4) * (level-long-level.mean(-1,keepdim=True))
        if kind == 'dc_only':
            ac = torch.zeros_like(ac)
        elif kind == 'ac_only':
            level = torch.zeros_like(level)
        fraction = support.float().mean(-2,keepdim=True)
        scale = ((fraction-.40)/.60).clamp(0,1)
        cap = self.cfg['cap_dn']/255
        correction = zero_level_box(ac*strength,base,support,cap,target_mean=level*scale*strength)
        return torch.where(support,base+correction,prior)
