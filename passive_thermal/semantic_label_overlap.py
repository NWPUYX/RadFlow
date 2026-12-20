"""Transfer supervision only between the audited labels that two heads share."""

import torch
from torch.nn import functional as F


# Dataset IDs follow the indexed masks. Ambiguous bike/motorcycle and all
# background labels have no cross-domain supervision.
OVERLAP = {
    ("mfnet", "soda"): ((1, 10), (2, 1), (7, 14)),
    ("mfnet", "fmb"): ((1, 9), (2, 8)),
    ("soda", "fmb"): ((1, 8), (2, 3), (4, 1), (5, 14), (10, 9), (11, 13), (18, 7), (20, 2)),
}


def overlap_lookup(model, device):
    maps = {domain: [] for domain in model.heads}
    for (left, right), pairs in OVERLAP.items():
        for source, other, matches in ((left, right, pairs), (right, left, tuple((b, a) for a, b in pairs))):
            known, targets = zip(*matches, strict=True)
            indices = torch.tensor(targets, device=device)
            if max(known) >= model.heads[source].out_channels or max(targets) >= model.heads[other].out_channels:
                raise ValueError("A shared label does not exist in the corresponding classification head.")
            table = torch.full((256,), 255, device=device, dtype=torch.long)
            table[torch.tensor(known, device=device)] = torch.arange(len(known), device=device)
            maps[source].append((other, indices, table))
    return maps


def overlap_loss(model, features, labels, assignments, to_window):
    terms = []
    for other, indices, table in assignments:
        truth = table[labels.long()]
        supported = truth != 255
        if not supported.any():
            continue
        head = model.heads[other]
        scores = F.conv2d(features, head.weight[indices], head.bias[indices])
        losses = F.cross_entropy(to_window(scores), truth, ignore_index=255, reduction="none")
        n_classes = len(indices)
        flattened = truth.clamp_max(n_classes - 1).flatten()
        counts = losses.new_zeros(n_classes).scatter_add_(0, flattened, supported.flatten().float())
        totals = losses.new_zeros(n_classes).scatter_add_(0, flattened, losses.flatten())
        terms.append((totals / counts.clamp_min(64)).sum() / (counts > 0).sum().clamp_min(1))
    return torch.stack(terms).mean() if terms else features.sum() * 0.
