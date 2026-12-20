"""Pointwise clean thermal teacher alignment in native image coordinates."""

import torch
from torch.nn import functional as F


def native_student_features(model, image, dataset, fusion_moments=None, evidence_stage=None):
    source = (image.float() - .5) / .25
    stages = []
    for stage in model.backbone.stages:
        source = stage(source)
        stages.append(source)
    size = stages[0].shape[-2:]
    lateral = [F.interpolate(layer(value), size=size, mode="bilinear", align_corners=False)
               for layer, value in zip(model.backbone.projections, stages, strict=True)]
    fused = torch.cat(lateral[::-1], dim=1)
    if fusion_moments is None:
        dense = model.backbone.fuse(fused)
    else:
        project, norm, activate, dropout = model.backbone.fuse
        normalized = F.batch_norm(project(fused), fusion_moments.center, fusion_moments.variance,
                                  norm.weight, norm.bias, training=False, eps=norm.eps)
        dense = dropout(activate(normalized))
    scores = model.heads[dataset](dense)
    logits = F.interpolate(scores.float(), size=image.shape[-2:], mode="bilinear", align_corners=False)
    return logits, dense if evidence_stage is None else stages[evidence_stage]


def aligned_feature_loss(dense, teacher, labels, windows, image_shape, teacher_patch, projection):
    height, width = image_shape
    rows, columns = teacher.shape[-2:]
    center_y = torch.arange(rows, device=labels.device) * teacher_patch + teacher_patch // 2
    center_x = torch.arange(columns, device=labels.device) * teacher_patch + teacher_patch // 2
    yy, xx = torch.meshgrid(center_y, center_x, indexing="ij")
    grid = torch.stack((2 * (xx + .5) / width - 1, 2 * (yy + .5) / height - 1), dim=-1)
    at_tokens = F.grid_sample(dense.float(), grid.expand(len(dense), -1, -1, -1),
                             align_corners=False, padding_mode="border")
    mapped = F.normalize(projection(at_tokens), dim=1, eps=1e-6)
    target = F.normalize(teacher.detach().float(), dim=1, eps=1e-6)
    error = 1 - (mapped * target).sum(1)
    patch_y, patch_x = labels.shape[-2:]
    costs = []
    for values, label, (top, left) in zip(error, labels, windows, strict=True):
        y = yy - top
        x = xx - left
        support = ((yy < height - 3) & (xx < width - 3) & (y >= 3) & (y < patch_y - 3) &
                   (x >= 3) & (x < patch_x - 3))
        y, x = y.clamp(3, patch_y - 4), x.clamp(3, patch_x - 4)
        center = label[y, x]
        support &= (center != 255) & (label[y - 3, x] == center) & (label[y + 3, x] == center)
        support &= (label[y, x - 3] == center) & (label[y, x + 3] == center)
        for key in center[support].unique():
            costs.append(values[support & (center == key)].mean())
    return torch.stack(costs).mean() if costs else mapped.sum() * 0
