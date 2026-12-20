"""Test vertical-edge-weighted smoothing risk with the frozen RF27 model."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .axis_frequency import lowpass
from .metrics import SegmentationMetrics, boundaries
from .spectral_axis_study import restoration, semantics
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms, projection, propose
from .unified_risk_study import SCALES, smoother_diagonal, verify_weights
from .unified_semantic_study import validation
from .unified_study import DATASETS, rows_for, state


METHODS = ("rf27", "projection", "rf19", "risk_global", "blend_uniform", "blend_edge")


def edge_weights(fixed):
    pair = (fixed.diff(dim=-1).abs() >= 8 / 255).float()
    counts = F.avg_pool2d(pair, (9, 1), stride=1, padding=(4, 0), count_include_pad=False)
    persistence = (counts >= .75).float().mean(dim=-2)
    score = torch.maximum(F.pad(persistence, (1, 0)), F.pad(persistence, (0, 1)))
    return 1 + (score / score.mean(dim=-1, keepdim=True).clamp_min(.01)).clamp_max(4)


def gather_levels(values, index):
    return values.gather(1, index[:, None, None].expand(-1, 1, values.size(-1)))


def best_pair(signal, choices, diagonal, variance, importance):
    """Minimize the quadratic risk along all segments between candidate smoothers."""
    importance = importance / importance.sum(dim=-1, keepdim=True)
    a, b = torch.triu_indices(choices.size(1), choices.size(1), offset=1, device=choices.device)
    baseline = choices[:, a]
    step = choices[:, b] - baseline
    residual = baseline - signal
    curvature = (step.square() * importance).sum(-1)
    diagonal_benefit = ((diagonal[b] - diagonal[a]) * importance).sum(-1)
    slope = (residual * step * importance).sum(-1) + variance.squeeze(-1) * diagonal_benefit
    mix = (-slope / curvature.clamp_min(1e-12)).clamp(0, 1)
    candidates = baseline + mix.unsqueeze(-1) * step
    diagonal_value = diagonal[a] + mix.unsqueeze(-1) * (diagonal[b] - diagonal[a])
    risk = ((candidates - signal).square() * importance).sum(-1) + (
        2 * variance.squeeze(-1) * (diagonal_value * importance).sum(-1))
    return gather_levels(candidates, risk.argmin(dim=1))


def candidate_levels(profile, weights=None):
    signal = profile.reshape(-1, 1, profile.size(-1))
    deviation = signal.diff(dim=-1).abs().median(dim=-1, keepdim=True).values
    variance = (deviation / ((12 ** .5) * (1 - 2 ** -.5))).square().clamp_min((.5 / 255) ** 2)
    candidates = torch.cat([lowpass(signal, sigma) for sigma in SCALES], dim=1)
    diagonal = torch.stack([smoother_diagonal(signal, sigma) for sigma in SCALES])
    scores = ((candidates - signal).square() + 2 * variance * diagonal).mean(dim=-1)
    hard = gather_levels(candidates, scores.argmin(dim=1))
    mixed = best_pair(signal, candidates, diagonal, variance, torch.ones_like(signal))
    weighted = best_pair(signal, candidates, diagonal, variance, weights) if weights is not None else mixed
    return tuple(value.view_as(profile) for value in (hard, mixed, weighted))


def methods(pipeline, raw, prior):
    model = pipeline.candidate
    output, _, _, _, _, route = model.choices(raw, prior)
    active = (route == 1).view(-1, 1, 1, 1)
    fixed = projection(raw)
    if not active.any():
        return dict(zip(METHODS, (output, fixed, prior, output, output, output), strict=True))
    latent = model.completion.features((fixed - .5) * 4)
    columns = model.completion.estimate(latent).unsqueeze(-2)
    rows = model.completion.estimate(latent.transpose(-1, -2)).unsqueeze(-1)
    raw_col, raw_row = axis_terms(raw)
    col_gap, row_gap = raw_col - columns, (raw_row - rows).transpose(-1, -2)
    scene = fixed + columns + rows
    control = (scene + lowpass(col_gap, pipeline.spectral_sigma)
               + lowpass(row_gap, pipeline.spectral_sigma).transpose(-1, -2)).clamp(0, 1)
    proposals = [torch.where(active, (scene + col + row.transpose(-1, -2)).clamp(0, 1), output)
                 for col, row in zip(candidate_levels(col_gap, edge_weights(fixed)),
                                     candidate_levels(row_gap), strict=True)]
    return dict(zip(METHODS, (torch.where(active, control, output), fixed, prior, *proposals), strict=True))


class BoundaryMetrics(SegmentationMetrics):
    def __init__(self, classes):
        super().__init__(classes)
        self.counts = np.zeros(4, dtype=np.int64)

    def add(self, output, target, ignore, eligible, selection=False):
        super().add(output, target, ignore, eligible, selection)
        target = target[0]
        valid = target != ignore
        truth = boundaries(target, valid)
        pred = boundaries(output["label"][0, 0], valid)
        near_truth = F.max_pool2d(truth[None, None].float(), 5, 1, 2)[0, 0].bool()
        near_pred = F.max_pool2d(pred[None, None].float(), 5, 1, 2)[0, 0].bool()
        self.counts += (int((pred & near_truth).sum()), int(pred.sum()), int((truth & near_pred).sum()), int(truth.sum()))

    def result(self, report_without_background=False):
        result = super().result(report_without_background)
        tp_pred, pred, tp_truth, truth = self.counts
        precision = float(tp_pred / max(1, pred))
        recall = float(tp_truth / max(1, truth))
        result["boundary_f1_tolerance_2"] = 2 * precision * recall / max(1e-12, precision + recall)
        return result


def paired_vertical_interval(methods, baseline="rf27", candidates=METHODS[-3:]):
    base = methods[baseline]["rows"]
    ids = sorted({row["source_position"] for row in base})
    sampled = np.random.default_rng(28042).integers(len(ids), size=(4000, len(ids)))
    counts = np.array([sum(r["vertical_edge"]["pixels"] for r in base if r["source_position"] == index)
                       for index in ids])
    report = {}
    for name in candidates:
        rows = methods[name]["rows"]
        if [(r["source_position"], r["seed"]) for r in base] != [(r["source_position"], r["seed"]) for r in rows]:
            raise RuntimeError("The safety-rate bootstrap requires matched source images and seeds.")
        changes = np.array([sum(after["vertical_edge"]["worsened_pixels"] - before["vertical_edge"]["worsened_pixels"]
                                for before, after in zip(base, rows, strict=True) if before["source_position"] == index)
                            for index in ids])
        interval = np.quantile(changes[sampled].sum(1) / counts[sampled].sum(1).clip(1), (.025, .975))
        report[name] = {"source_count": len(ids), "difference": float(changes.sum() / max(1, counts.sum())),
                        "percentile_95_interval": interval.tolist()}
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent, origin, rf26 = (run.parent / cfg[key] for key in ("parent", "origin", "comparison"))
    report = load(parent / "summary.json")
    previous = load(origin / "summary.json")
    previous_audit = load(rf26 / "rf25-audit.json")
    if previous_audit["checkpoint_sha256"] != previous["checkpoint_sha256"]:
        raise RuntimeError("The strong references are attached to a different parent.")
    state(run, "starting", selected_step=report["step"])
    verify_weights(parent, origin)
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(parent / "weights/unified.pt", report["checkpoint_sha256"], "cuda")
    identifiers = load(parent / "splits.json")
    if identifiers != load(origin / "splits.json"):
        raise RuntimeError("RF27 and RF25 comparison panels differ.")
    panels = {}
    for name in DATASETS:
        manifest, rows = rows_for(name, "val")
        indexed = {row["id"]: row for row in rows}
        panels[name] = (manifest.classes, [indexed[key] for key in identifiers[name]["validation"]])
    state(run, "replaying_rf27_selection")
    refit = validation(pipeline, panels)
    maximum_difference = max(abs(value - report["semantic_validation"][name][case])
                             for name, scores in refit.items() for case, value in scores.items())
    if maximum_difference > .0005:
        raise RuntimeError(f"RF27 replay differs by {maximum_difference:.5f}.")
    save(run / "rf27-audit.json", {"checkpoint_sha256": report["checkpoint_sha256"], "rf27": refit,
                                  "rf25": previous_audit["rf25_selected"],
                                  "same_panel_references": previous_audit["strong_same_panel"],
                                  "selection_replay_max_delta": maximum_difference,
                                  "exact_frozen_correction_weights": True})
    radiometry = restoration(pipeline, cfg, run, "cuda", methods)
    save(run / "restoration-development.json", radiometry)
    ids = {name: {"sources": identifiers[name]["validation"]} for name in DATASETS}
    results = semantics(pipeline, ids, run, "cuda", methods, METHODS, BoundaryMetrics)
    save(run / "segmentation-development.json", results)
    save(run / "summary.json", {"status": "complete", "stage": "development_only",
                               "checkpoint_sha256": report["checkpoint_sha256"], "semantic_conditions": results,
                               "paired_vertical_safety": paired_vertical_interval(radiometry["matched_holdout"]["additive"]),
                               "radiometry": {split: {condition: {name: value["summary"] for name, value in by_name.items()}
                                                      for condition, by_name in cases.items()}
                                              for split, cases in radiometry.items()}})
    state(run, "complete", kind="risk_blend_probe")


if __name__ == "__main__":
    main()
