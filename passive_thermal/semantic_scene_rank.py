"""Re-rank candidates using prototypes made from spatially held-out thermal features."""

import torch
from torch.nn import functional as F

from .native_thermal_alignment import native_student_features
from .semantic_context_radflow import tiled_logits
from .semantic_rank_radflow import FEATURES, SemanticRankRadFlow, rank_features, rerank


SCENE_FEATURES = FEATURES + 1
SCENE_DEPENDENCIES = ("native_thermal_alignment.py", "semantic_context_radflow.py")
EVIDENCE_STAGE = 2
BLOCKS_PER_AXIS = 4
MIN_ANCHORS = 4
ANCHOR_MARGIN = .75


def scene_affinities(dense, native, tiled):
    """Return class similarities built without anchors from the query's spatial block."""
    height, width = dense.shape[-2:]
    native_top, tiled_top = (F.interpolate(logits.float(), size=(height, width), mode="bilinear",
                                           align_corners=False).topk(2, dim=1) for logits in (native, tiled))
    labels = native_top.indices[:, 0]
    agreed = labels == tiled_top.indices[:, 0]
    for view in (native_top, tiled_top):
        agreed &= view.values[:, 0] - view.values[:, 1] >= ANCHOR_MARGIN
    assignments = F.one_hot(labels.flatten(1), native.shape[1]).float()
    assignments = assignments * agreed.flatten(1).unsqueeze(-1)

    ys = torch.arange(height, device=dense.device) * BLOCKS_PER_AXIS // height
    xs = torch.arange(width, device=dense.device) * BLOCKS_PER_AXIS // width
    block_id = (ys[:, None] * BLOCKS_PER_AXIS + xs).flatten()
    folds = torch.arange(BLOCKS_PER_AXIS ** 2, device=dense.device)
    outside = folds[:, None] != block_id
    eligible = assignments[:, None] * outside[None, :, :, None]
    with torch.autocast(device_type=dense.device.type, enabled=False):
        features = F.normalize(dense.float().flatten(2).transpose(1, 2), dim=-1, eps=1e-6)
        centers = torch.einsum("bfnk,bnd->bfkd", eligible, features)
        reliable = (eligible.sum(dim=2) >= MIN_ANCHORS) & (centers.norm(dim=-1) > 1.e-6)
        centers = F.normalize(centers, dim=-1, eps=1e-6)
        affinities = torch.einsum("bfkd,bnd->bfnk", centers, features)
    positions = torch.arange(len(block_id), device=dense.device)
    cosine = affinities[:, block_id, positions].transpose(1, 2).reshape(len(dense), -1, height, width)
    support = reliable[:, block_id].transpose(1, 2).reshape_as(cosine)
    return cosine, support


def scene_rank_views(base, raw, dataset):
    corrected = base(raw)
    tiled = tiled_logits(base.candidate, corrected, dataset)
    native, dense = native_student_features(base.candidate, corrected, dataset, evidence_stage=EVIDENCE_STAGE)
    fused = torch.lerp(native, tiled, base.context_amount)
    ids, scores, features = rank_features(fused, native, tiled)
    cosine, support = scene_affinities(dense, native, tiled)
    cosine = F.interpolate(cosine, size=ids.shape[-2:], mode="nearest-exact").gather(1, ids)
    support = F.interpolate(support.float(), size=ids.shape[-2:], mode="nearest-exact").gather(1, ids).bool()
    compare = support & support[:, :1]
    cue = torch.where(compare, 3. * (cosine - cosine[:, :1]), 0.)
    extended = torch.cat((features, cue.unsqueeze(-1)), dim=-1)
    return corrected, fused, ids, scores, extended


class SemanticSceneRankRadFlow(SemanticRankRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amount == 0.:
            return self.base(raw, dataset)
        corrected, fused, ids, scores, features = scene_rank_views(self.base, raw, dataset)
        return corrected, rerank(fused, ids, scores, features, self.tables[dataset], self.amount)
