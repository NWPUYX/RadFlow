"""Align student affinities with frozen thermal-pretrained features during training."""

from pathlib import Path

import torch
from torch.nn import functional as F

from .column_correction import digest
from .comparison_segmentation import AnyThermalSeg
from .study import load


def teacher_provenance(comparison):
    assets = comparison / "assets"
    name = "any-mfnet.bin"
    measured = digest(assets / name)
    if measured != load(comparison / "config.json")["asset_sha256"][name]:
        raise ValueError("The reviewed thermal backbone asset changed.")
    return {"thermal_teacher_asset_sha256": measured, "thermal_teacher_source_sha256": digest(Path(__file__)),
            "thermal_teacher_vit_sha256": digest(Path(__file__).with_name("comparison_segmentation.py"))}


def frozen_teacher(comparison):
    return AnyThermalSeg(comparison / "assets", 1).backbone.cuda().eval().requires_grad_(False)


def teacher_positions(shape, image_size, patch, device):
    height, width = image_size
    rows, columns = (torch.arange(count, device=device) * patch + patch // 2 for count in shape)
    x = (2 * (columns + .5) / width - 1).clamp(-1, 1)
    y = (2 * (rows + .5) / height - 1).clamp(-1, 1)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)[None], rows.clamp_max(height - 1), columns.clamp_max(width - 1)


def affinity_loss(student, teacher, labels, classes, patch, step):
    """Compare affinities on deterministic, class-balanced samples of clean tokens."""
    grid, y, x = teacher_positions(teacher.shape[-2:], labels.shape[-2:], patch, labels.device)
    matched = F.grid_sample(student.float(), grid.expand(len(student), -1, -1, -1),
                            padding_mode="border", align_corners=False)
    full_targets = labels[:len(teacher), y[:, None], x[None, :]].flatten(1)
    clean, degraded = matched.flatten(2).chunk(2, dim=0)
    reference = teacher.float().detach().flatten(2)
    losses = []
    for student_clean, student_degraded, fixed, target in zip(clean, degraded, reference, full_targets, strict=True):
        cells = []
        for label in target.unique().tolist():
            if 0 <= label < classes:
                supported = (target == label).nonzero(as_tuple=True)[0]
                count = min(12, len(supported))
                positions = (torch.arange(count, device=target.device) * len(supported) // count + step) % len(supported)
                cells.append(supported[positions])
        if not cells:
            continue
        index = torch.cat(cells)
        if len(index) < 2:
            continue
        def relations(view):
            normal = F.normalize(view[:, index], dim=0, eps=1e-6)
            return normal.T @ normal
        reference_relations = relations(fixed)
        mask = torch.triu(torch.ones_like(reference_relations, dtype=torch.bool), diagonal=1)
        for view in (student_clean, student_degraded):
            losses.append(F.smooth_l1_loss(relations(view)[mask], reference_relations[mask], beta=.1))
    return torch.stack(losses).mean() if losses else student.sum() * 0
