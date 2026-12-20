"""Compare projection-guided column safeguards using one frozen RF27 checkpoint."""

import argparse
from pathlib import Path

import torch

from .blend_axis_study import BoundaryMetrics, edge_weights, methods as blend, paired_vertical_interval
from .spectral_axis_study import restoration, semantics
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms
from .unified_study import DATASETS, state


FIXED = ("rf27", "projection", "blend_uniform")
STRENGTHS = {"guard_025": .25, "guard_050": .50, "guard_100": 1.0}
METHODS = (*FIXED, *STRENGTHS)


def anchored_update(candidate, anchor, confidence):
    """Keep updates within supported columns and preserve the frame mean before clipping."""
    col_difference, _ = axis_terms(anchor - candidate)
    supported_mean = (col_difference * confidence).sum(dim=-1, keepdim=True) / (
        confidence.sum(dim=-1, keepdim=True).clamp_min(1e-8))
    return confidence * (col_difference - supported_mean)


def methods(pipeline, raw, prior):
    controls = blend(pipeline, raw, prior)
    base = controls["blend_uniform"]
    result = {name: controls[name] for name in FIXED}
    model = pipeline.candidate
    probability = model.classify(raw, prior).softmax(dim=1)
    additive = (probability[:, 1:].sum(dim=1) > model.threshold) & (probability[:, 1] >= probability[:, 2])
    if not additive.any():
        return {**result, **dict.fromkeys(STRENGTHS, base)}
    reference = pipeline.bias(raw.clamp(0, 1))[0]
    confidence = (edge_weights(controls["projection"]) - 1).unsqueeze(-2) / 4
    update = anchored_update(base, reference, confidence)
    active = additive.view(-1, 1, 1, 1)
    for name, strength in STRENGTHS.items():
        candidate = (base + strength * update).clamp(0, 1)
        result[name] = torch.where(active, candidate, base)
    return result


def report_radiometry(radiometry):
    return {
        split: {
            condition: {
                method: {**values["summary"], "vertical_edge_gradient_mae_dn":
                         255 * sum(row["vertical_edge"]["edge_horizontal_absolute_error_sum"] for row in values["rows"])
                         / max(1, sum(row["vertical_edge"]["edge_horizontal_pairs"] for row in values["rows"]))}
                for method, values in methods.items()}
            for condition, methods in cases.items()}
        for split, cases in radiometry.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    previous = load(run.parent / cfg["evidence"] / "summary.json")
    report = load(parent / "summary.json")
    if previous["checkpoint_sha256"] != report["checkpoint_sha256"]:
        raise RuntimeError("The guard is being compared against a different frozen checkpoint.")
    state(run, "starting_guard_compare")
    pipeline = load_unified(parent / "weights/unified.pt", report["checkpoint_sha256"], "cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    radiometry = restoration(pipeline, cfg, run, "cuda", methods)
    save(run / "restoration-development.json", radiometry)
    identifiers = load(parent / "splits.json")
    ids = {name: {"sources": identifiers[name]["validation"]} for name in DATASETS}
    results = semantics(pipeline, ids, run, "cuda", methods, METHODS, BoundaryMetrics)
    save(run / "segmentation-development.json", results)
    save(run / "summary.json", {"status": "complete", "stage": "development_only",
                               "checkpoint_sha256": report["checkpoint_sha256"], "semantic_conditions": results,
                               "paired_vertical_safety": paired_vertical_interval(
                                   radiometry["matched_holdout"]["additive"], "blend_uniform", STRENGTHS),
                               "radiometry": report_radiometry(radiometry)})
    state(run, "complete", kind="column_guard_probe")


if __name__ == "__main__":
    main()
