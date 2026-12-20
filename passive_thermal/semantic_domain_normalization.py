"""Read fixed fusion normalization moments for the requested segmentation domain."""

from types import MethodType

import torch
from torch import nn

from .native_thermal_alignment import native_student_features


class FusionMoments(nn.Module):
    def __init__(self, center, variance, reference):
        super().__init__()
        self.register_buffer("center", center.to(reference).clone())
        self.register_buffer("variance", variance.to(reference).clone())


def segment_by_domain(candidate, image, dataset):
    return native_student_features(candidate, image, dataset, candidate.fusion_moments[dataset])[0]


def attach_fusion_moments(candidate, tables):
    if set(tables) != set(candidate.heads):
        raise ValueError("Missing or unexpected fusion normalization domains.")
    reference = candidate.backbone.fuse[1].running_mean
    moments = {}
    for domain, (center, variance) in tables.items():
        if (center.shape != reference.shape or variance.shape != reference.shape or
                not torch.isfinite(center).all() or not torch.isfinite(variance).all() or (variance < 0).any()):
            raise ValueError(f"Invalid fusion normalization moments for {domain}.")
        moments[domain] = FusionMoments(center, variance, reference)
    candidate.fusion_moments = nn.ModuleDict(moments)
    candidate.segment = MethodType(segment_by_domain, candidate)
