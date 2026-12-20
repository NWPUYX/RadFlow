"""Evaluate the frozen RadFlow guard on a wider development panel and isolate axis errors."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .blend_axis_study import BoundaryMetrics, paired_vertical_interval
from .column_correction import window
from .comparison_runtime import precision
from .data import known_offsets
from .gain_eval import reference_masks
from .gain_study import statistics
from .guard_axis_study import methods as guarded
from .public_destripe import generate_author_default
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms, propose
from .unified_risk_study import compare_strong
from .unified_study import (
    DATASETS, add_segmentation, augment, choose_rows, common_segmenter, quality_summary, rows_for, state,
)


OUTPUTS = ("rf27", "blend_uniform", "guard_050", "projection", "oracle_row", "oracle_col", "oracle_both")
MEASURE_SEG = ("observed", "0.06")


def with_oracle_axes(prediction, clean):
    """Counterfactual evaluation with the true row and column levels, never used in inference."""
    column, row = axis_terms(prediction - clean)
    return tuple(value.clamp(0, 1) for value in (prediction - row, prediction - column, prediction - row - column))


def choose_panels(run, cfg, additional_exclusions=None):
    records = [load(run.parent / previous / "splits.json") for previous in cfg["exclude_panels"]]
    panels, splits = {}, {}
    for index, name in enumerate(DATASETS):
        manifest, all_rows = rows_for(name, "val")
        excluded = {source for record in records for key in ("validation", "calibration", "diagnostic_ids", "source_ids")
                    if isinstance(record[name].get(key), list) for source in record[name][key]}
        if additional_exclusions is not None:
            excluded.update(additional_exclusions[name])
        eligible = [row for row in all_rows if row["id"] not in excluded]
        selected = choose_rows(eligible, cfg["sources_per_domain"], cfg["panel_seed"] + index)
        if len(selected) != cfg["sources_per_domain"]:
            raise ValueError(f"Insufficient development sources outside prior panels for {name}.")
        panels[name] = (manifest.classes, selected)
        splits[name] = {"eligible": len(eligible), "excluded": len(excluded), "source_ids": [r["id"] for r in selected]}
    save(run / "splits.json", splits)
    return panels


def input_views(clean, source_id, key):
    (row, col), _ = known_offsets(*clean.shape[-2:], .06, f"paper-comparison:{source_id}")
    striped = clean + (row[:, None] + col[None, :]).to(clean)
    variants = [("observed", clean), ("0.06", striped)]
    for seed in (1211, 3007):
        rng = np.random.default_rng(seed * 100003 + key)
        additive, _ = augment(clean, rng, affine=False, condition=1)
        affine, _ = generate_author_default(clean, np.random.RandomState(seed * 100003 + key))
        variants.extend((("additive_mixed", additive), ("author_script", affine)))
    return variants


def measure(clean, raw, prediction, bias, masks, kernel, source, identifier, repeat):
    clipped = prediction.clamp(0, 1)
    error = clipped - clean
    exact = torch.equal(raw, prediction)
    dc = error.mean()
    col, row = axis_terms(error)
    remaining = error - dc - col - row
    values = statistics(clean, clipped, bias, masks,
                        (prediction - raw).abs().amax(-2, keepdim=True) > 0, kernel)
    values.update(
        source_position=source, source_id=identifier, seed=repeat, exact_input=exact, accepted=not exact,
        mse=error.square().mean().item(), frame_dc_dn=dc.item() * 255,
        column_component_mse_dn2=col.square().mean().item() * (255 ** 2),
        row_component_mse_dn2=row.square().mean().item() * (255 ** 2),
        remaining_component_mse_dn2=remaining.square().mean().item() * (255 ** 2),
        axis_rmse_dn=error.mean(-2).square().mean().sqrt().item() * 255,
        within_column_rmse_dn=(error - error.mean(-2, keepdim=True)).square().mean().sqrt().item() * 255,
        vertical_gradient_mae_dn=error.diff(dim=-2).abs().mean().item() * 255,
    )
    return values


def radiometric_summary(rows):
    values = quality_summary(rows)
    edge_pairs = sum(row["vertical_edge"]["edge_horizontal_pairs"] for row in rows)
    values["vertical_edge_gradient_mae_dn"] = (
        255 * sum(row["vertical_edge"]["edge_horizontal_absolute_error_sum"] for row in rows) / max(1, edge_pairs))
    for name in ("column_component_mse_dn2", "row_component_mse_dn2", "remaining_component_mse_dn2"):
        values[name] = float(np.mean([row[name] for row in rows]))
    return values


@torch.inference_mode()
def evaluate(run, pipeline, panels, method_provider=guarded, outputs=OUTPUTS, oracle_base="guard_050",
             metric_factory=BoundaryMetrics, view_provider=input_views, semantic_conditions=MEASURE_SEG,
             additional_oracles=None, semantic_readout=None):
    kernel = window("cuda")
    source_index = 0
    restoration, parsing, routes = {}, {}, {}
    readout = pipeline.candidate.segment if semantic_readout is None else semantic_readout
    for name, (classes, images) in panels.items():
        state(run, "expanded_development", dataset=name, frames=len(images))
        frozen_segmenter, sha = common_segmenter(name, classes)
        measurements = defaultdict(lambda: defaultdict(list))
        route_counts = defaultdict(lambda: defaultdict(int))
        scored = {condition: {branch: {model: metric_factory(classes) for model in outputs}
                              for branch in ("unified_head", "frozen_cascade")} for condition in semantic_conditions}
        for image in images:
            truth = image["image"][None].to(device="cuda", dtype=torch.float32)
            masks = reference_masks(truth)
            for repeat, (condition, raw) in enumerate(view_provider(truth, image["id"], source_index)):
                prior = propose(raw, pipeline.restorer, pipeline.bias, pipeline.option)
                base = method_provider(pipeline, raw, prior)
                for label, value in zip(OUTPUTS[-3:], with_oracle_axes(base[oracle_base], truth), strict=True):
                    base[label] = value
                if additional_oracles is not None:
                    base.update(additional_oracles(base[oracle_base], truth))
                probability = pipeline.candidate.classify(raw, prior).softmax(dim=1)
                route = torch.where(probability[:, 1:].sum(dim=1) > pipeline.candidate.threshold,
                                    probability[:, 1:].argmax(dim=1) + 1, 0)
                route_counts[condition][str(int(route[0]))] += 1
                bias = pipeline.bias(raw.clamp(0, 1))[0]
                for label in outputs:
                    values = measure(truth, raw, base[label], bias, masks, kernel, source_index, image["id"], repeat)
                    measurements[condition][label].append(values)
                if condition in scored:
                    variants = torch.cat([base[label] for label in outputs])
                    with precision():
                        logits = (readout(variants, name), frozen_segmenter(variants))
                    for sets, prediction in zip(scored[condition].values(), logits, strict=True):
                        for index, meter in enumerate(sets.values()):
                            add_segmentation(meter, prediction[index:index+1], image["label"])
            source_index += 1
        restoration[name] = measurements
        parsing[name] = {
            "frozen_segmenter_sha256": sha,
            "conditions": {condition: {branch: {label: value.result() for label, value in models.items()}
                                        for branch, models in lane.items()} for condition, lane in scored.items()},
        }
        routes[name] = route_counts
    return restoration, parsing, routes


def pooled_rows(restoration, condition, outputs=OUTPUTS):
    return {label: {"rows": [row for one_domain in restoration.values() for row in one_domain[condition][label]]}
            for label in outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    base = load(parent / "summary.json")
    evidence = load(run.parent / cfg["fixed_guard_evidence"] / "summary.json")
    if base["checkpoint_sha256"] != evidence["checkpoint_sha256"]:
        raise ValueError("The previously evaluated guard belongs to a different checkpoint.")
    torch.backends.cuda.matmul.allow_tf32 = True
    state(run, "starting_expanded_development")
    pipeline = load_unified(parent / "weights/unified.pt", base["checkpoint_sha256"], "cuda")
    panels = choose_panels(run, cfg)
    restoration, parsing, routes = evaluate(run, pipeline, panels)
    save(run / "restoration-development.json", restoration)
    save(run / "segmentation-development.json", parsing)
    del pipeline
    torch.cuda.empty_cache()
    references = compare_strong(panels, run)
    conditions = ("observed", "0.06", "additive_mixed", "author_script")
    pooled = {case: pooled_rows(restoration, case) for case in conditions}
    save(run / "summary.json", {
        "status": "complete", "stage": "expanded_development_only", "checkpoint_sha256": base["checkpoint_sha256"],
        "frozen_guard": "guard_050", "routes": routes, "semantic_conditions": parsing, "strong_references": references,
        "pooled_radiometry": {case: {label: radiometric_summary(result["rows"]) for label, result in values.items()}
                              for case, values in pooled.items()},
        "by_domain_radiometry": {
            name: {case: {label: radiometric_summary(rows) for label, rows in values.items()}
                   for case, values in cases.items()} for name, cases in restoration.items()},
        "mixed_additive_paired_safety": paired_vertical_interval(
            pooled["additive_mixed"], "guard_050", ("blend_uniform", "oracle_row", "oracle_col", "oracle_both")),
    })
    state(run, "complete", kind="axis_attribution")


if __name__ == "__main__":
    main()
