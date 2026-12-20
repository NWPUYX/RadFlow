"""Give compact semantic regions supervision beyond their pixel area."""

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F


def region_weights(target):
    labels = target.numpy()
    weights = np.zeros_like(labels, dtype=np.float32)
    connectivity = np.ones((3, 3), dtype=np.uint8)
    for label in np.unique(labels):
        if label == 255:
            continue
        mask = labels == label
        regions, _ = ndimage.label(mask, structure=connectivity)
        masses = np.bincount(regions.reshape(-1))
        value = np.reciprocal(np.sqrt(np.maximum(masses, 64))).astype(np.float32)
        weights[mask] = value[regions[mask]]
    return torch.from_numpy(weights)


def weighted_clean_ce(logits, labels, weights, total_mass):
    ce = F.cross_entropy(logits, labels, ignore_index=255, reduction="none")
    return (ce * weights).sum() / total_mass.clamp_min(1e-6)
