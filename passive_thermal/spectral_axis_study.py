"""Test measured low-frequency radiance retention using one frozen RF22 bundle."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .column_correction import load_development, window
from .column_mean_study import radiometric_components
from .comparison_runtime import precision
from .data import known_offsets
from .gain_eval import reference_masks
from .gain_study import statistics
from .metrics import SegmentationMetrics
from .public_destripe import generate_author_default
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms, projection, propose
from .unified_study import (
    CONDITIONS, DATASETS, add_segmentation, augment, common_segmenter, quality_summary, rows_for, state,
)


SCALES = (3, 6, 12, 24)
METHODS = ("rf22", "raw", "projection", "rf19", *(f"retain_{sigma}" for sigma in SCALES))
SEEDS = (71210, 42, 2027, 71021)


def lowpass(profile, sigma):
    shape = profile.shape
    signal = profile.reshape(-1, 1, shape[-1])
    radius = min(3 * sigma, shape[-1] - 1)
    offsets = torch.arange(-radius, radius + 1, device=profile.device, dtype=profile.dtype)
    kernel = (-.5 * (offsets / sigma).square()).exp()
    smooth = F.conv1d(F.pad(signal, (radius, radius), mode="reflect"),
                      (kernel / kernel.sum()).reshape(1, 1, -1)).view(shape)
    return smooth - smooth.mean(-1, keepdim=True)


def methods(pipeline, raw, prior):
    model = pipeline.candidate
    output, _, _, _, _, route = model.choices(raw, prior)
    protected = (route == 1).view(-1, 1, 1, 1)
    fixed = projection(raw)
    latent = model.completion.features((fixed - .5) * 4)
    predicted_columns = model.completion.estimate(latent).unsqueeze(-2)
    predicted_rows = model.completion.estimate(latent.transpose(-1, -2)).unsqueeze(-1)
    predicted = fixed + predicted_columns + predicted_rows
    if not torch.equal(predicted.clamp(0, 1)[protected.expand_as(output)], output[protected.expand_as(output)]):
        raise RuntimeError("The frozen additive branch changed.")
    columns, rows = axis_terms(raw)
    col_gap = columns - predicted_columns
    row_gap = (rows - predicted_rows).transpose(-1, -2)
    retained = [(predicted + lowpass(col_gap, sigma) + lowpass(row_gap, sigma).transpose(-1, -2)).clamp(0, 1)
                for sigma in SCALES]
    return dict(zip(METHODS, (output, raw, fixed, prior,
                              *(torch.where(protected, value, output) for value in retained)), strict=True))


@torch.inference_mode()
def restoration(pipeline, target, validation, device, method_provider=methods):
    clean = load_development(Path(target["development"]), "validation", device)
    masks = [reference_masks(frame) for frame in clean.split(1)]
    partitions = ("calibration", "matched_holdout")
    suites = defaultdict(lambda: defaultdict(list))
    kernel = window(device)
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        affine = torch.cat([generate_author_default(frame, rng)[0] for frame in clean.split(1)])
        additive, _ = augment(clean, np.random.default_rng(seed), affine=False, condition=1)
        groups = {"author_script": affine, "additive": additive}
        if seed == SEEDS[0]:
            groups["clean"] = clean
        for condition, samples in groups.items():
            state(validation, "restoration_spectral_probe", condition=condition, seed=seed)
            for index, (truth, raw, mask) in enumerate(zip(clean.split(1), samples.split(1), masks, strict=True)):
                prior = propose(raw, pipeline.restorer, pipeline.bias, pipeline.option)
                bias = pipeline.bias(raw.clamp(0, 1))[0]
                split = partitions[index >= 7]
                for label, output in method_provider(pipeline, raw, prior).items():
                    error = output.clamp(0, 1) - truth
                    exact = torch.equal(output, raw)
                    enabled = (output - raw).abs().amax(-2, keepdim=True) > 0
                    row = statistics(truth, output, bias, mask, enabled, kernel)
                    row.update(radiometric_components(output, truth, spectrum=True), seed=seed,
                               source_position=index, exact_input=exact, accepted=not exact,
                               mse=float(error.square().mean()),
                               axis_rmse_dn=float(error.mean(-2).square().mean().sqrt() * 255),
                               within_column_rmse_dn=float((error - error.mean(-2, keepdim=True)).square().mean().sqrt() * 255),
                               vertical_gradient_mae_dn=float(error.diff(dim=-2).abs().mean() * 255))
                    suites[(split, condition)][label].append(row)
    return {split: {condition: {name: {"summary": quality_summary(rows), "rows": rows}
                                for name, rows in metrics.items()}
                    for (current, condition), metrics in suites.items() if current == split}
            for split in partitions}


@torch.inference_mode()
def semantics(pipeline, previous, run, device, method_provider=methods, names=METHODS,
              metric_type=SegmentationMetrics):
    result = {}
    for dataset in DATASETS:
        state(run, "semantic_spectral_probe", dataset=dataset)
        manifest, rows = rows_for(dataset, "val")
        source_ids = previous[dataset]["sources"]
        by_id = {row["id"]: row for row in rows}
        frozen, checksum = common_segmenter(dataset, manifest.classes)
        subsets = {}
        for condition in CONDITIONS:
            pools = {lane: {name: metric_type(manifest.classes) for name in names}
                     for lane in ("unified_head", "frozen_cascade")}
            for identifier in source_ids:
                row = by_id[identifier]
                raw = row["image"][None].to(device, torch.float32)
                if condition != "observed":
                    (r, c), _ = known_offsets(*raw.shape[-2:], float(condition),
                                               f"paper-comparison:{identifier}")
                    raw = raw + (r[:, None] + c[None, :]).to(raw)
                prior = propose(raw, pipeline.restorer, pipeline.bias, pipeline.option)
                variants = method_provider(pipeline, raw, prior)
                images = torch.cat([variants[name] for name in names])
                with precision():
                    scores = (pipeline.candidate.segment(images, dataset), frozen(images))
                for metrics, predictions in zip(pools.values(), scores, strict=True):
                    for index, meter in enumerate(metrics.values()):
                        add_segmentation(meter, predictions[index:index+1], row["label"])
            subsets[condition] = {lane: {name: metric.result() for name, metric in metrics.items()}
                                  for lane, metrics in pools.items()}
        result[dataset] = {"sources": source_ids, "frozen_segmenter_sha256": checksum, "conditions": subsets}
    return result


def run_study(run, method_provider, names, details):
    run = run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    previous = load(parent / "summary.json")
    pipeline = load_unified(parent / "weights/unified.pt", previous["checkpoint_sha256"], "cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    radiometry = restoration(pipeline, cfg, run, "cuda", method_provider)
    save(run / "restoration-development.json", radiometry)
    metrics = semantics(pipeline, previous["semantic_conditions"], run, "cuda", method_provider, names)
    save(run / "segmentation-development.json", metrics)
    save(run / "summary.json", {"status": "complete", "stage": "development_only",
                               "checkpoint_sha256": previous["checkpoint_sha256"],
                               **details,
                               "radiometry": {split: {condition: {name: record["summary"]
                                                                for name, record in values.items()}
                                                      for condition, values in methods.items()}
                                              for split, methods in radiometry.items()},
                               "semantic_conditions": metrics})
    state(run, "complete", kind="spectral_probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run_study(args.run, methods, METHODS, {"profile_sigmas_px": SCALES})


if __name__ == "__main__":
    main()
