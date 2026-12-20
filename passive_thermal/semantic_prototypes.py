"""Compare class features to clean prototypes from a separate crop group."""

import torch
from torch.nn import functional as F


def prototype_fold(reference, reference_labels, query, query_labels, classes):
    refs = reference.reshape(-1, reference.shape[-1]).float().detach()
    target = reference_labels.reshape(-1)
    target_safe = target.clamp(0, classes - 1)
    membership = F.one_hot(target_safe, classes).float() * ((target >= 0) & (target < classes)).unsqueeze(-1)
    present = membership.sum(dim=0) >= 4
    if present.sum() < 2:
        return query.sum() * 0
    centers = F.normalize(membership.T @ F.normalize(refs, dim=1, eps=1e-6), dim=1, eps=1e-6)
    vectors = F.normalize(query.reshape(-1, query.shape[-1]).float(), dim=1, eps=1e-6)
    labels = query_labels.reshape(-1)
    label_safe = labels.clamp(0, classes - 1)
    valid = (labels >= 0) & (labels < classes) & present[label_safe]
    if not valid.any():
        return query.sum() * 0
    logits = (vectors[valid] @ centers.T) / .12
    logits = logits.masked_fill(~present, -1e4)
    selected = label_safe[valid]
    ce = F.cross_entropy(logits, selected, reduction="none")
    count = torch.bincount(selected, minlength=classes)
    counts = count[selected].clamp_min(1).to(ce.dtype)
    return (ce / counts).sum() / (count > 0).sum().clamp_min(1)


def matched_prototype_loss(features, labels, classes, step):
    """Use clean and degraded queries, excluding their own clean support crops."""
    offset_y, offset_x = divmod((step - 1) % 4, 2)
    targets = F.interpolate(labels[:, None].float(), size=features.shape[-2:], mode="nearest-exact")
    targets = targets[:, 0, offset_y::2, offset_x::2].long()
    embeddings = features[:, :, offset_y::2, offset_x::2].permute(0, 2, 3, 1)
    clean, noisy = embeddings.chunk(2, dim=0)
    clean_labels = targets[:len(clean)]
    losses = []
    for support in (0, 1):
        held = 1 - support
        queries = torch.cat((clean[held::2], noisy[held::2]))
        query_labels = clean_labels[held::2].repeat(2, 1, 1)
        losses.append(prototype_fold(clean[support::2], clean_labels[support::2],
                                     queries, query_labels, classes))
    return torch.stack(losses).mean()
