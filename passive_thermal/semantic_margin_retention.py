"""Preserve existing correct decisions while allowing new supervised decisions."""

import torch
from torch.nn import functional as F


def target_margin(scores, target):
    classes = scores.size(1)
    safe = target.clamp(0, classes - 1).unsqueeze(1)
    values, indices = scores.float().topk(2, dim=1)
    competing = torch.where(indices[:, :1] == safe, values[:, 1:], values[:, :1])
    return (scores.float().gather(1, safe) - competing).squeeze(1)


def class_average(cost, supported, target, classes):
    labels = target.clamp(0, classes - 1).flatten()
    sums = cost.new_zeros(classes).scatter_add_(0, labels, cost.flatten())
    support = cost.new_zeros(classes).scatter_add_(0, labels, supported.flatten().to(cost.dtype))
    return (sums / support.clamp_min(128)).sum() / (support > 0).sum().clamp_min(1)


def retention_loss(current, reference, target, class_balanced=False):
    old = target_margin(reference.detach(), target)
    new = target_margin(current, target)
    supported = (target != 255) & (old >= .25)
    floor = old.clamp_max(1.)
    shortage = F.relu(floor - new)
    cost = shortage.square() * supported
    if not class_balanced:
        return cost.sum() / supported.sum().clamp_min(1)
    return class_average(cost, supported, target, current.size(1))


def repair_loss(current, reference, target, paired=None):
    """Reverse the frozen model's moderately wrong decisions against its actual rival."""
    classes = current.size(1)
    safe = target.clamp(0, classes - 1).unsqueeze(1)
    anchor = reference.detach().float()
    best, rival = anchor.max(dim=1, keepdim=True)
    old = (anchor.gather(1, safe) - best).squeeze(1)
    supported = (target != 255) & (old < 0) & (old >= -1.)
    scores = current.float()
    gap = (scores.gather(1, safe) - scores.gather(1, rival)).squeeze(1)
    if paired is not None:
        other = paired.float()
        paired_gap = (other.gather(1, safe) - other.gather(1, rival)).squeeze(1)
        gap = torch.minimum(gap, paired_gap)
    shortage = F.relu(.10 - gap)
    cost = F.smooth_l1_loss(shortage, torch.zeros_like(shortage), reduction="none", beta=.25) * supported
    return class_average(cost, supported, target, classes)
