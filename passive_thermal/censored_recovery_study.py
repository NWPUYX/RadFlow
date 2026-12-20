"""Measure what saturation explains and compare two local recovery options."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import OUTPUTS, evaluate, input_views, measure, pooled_rows, radiometric_summary
from .axis_refinement import additive_mask
from .bidirectional_transfer_study import AMPLITUDES, SEEDS, audited_split
from .blend_axis_study import paired_vertical_interval
from .censored_recovery import censored_outputs
from .column_correction import load_development, window
from .data import known_offsets
from .gain_eval import reference_masks
from .gradient_transfer_study import ClassCoverageMetrics
from .public_destripe import generate_author_default
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import propose
from .unified_study import state


ARMS = ("rf39", "bound", "vertical", "projection", *OUTPUTS[-3:])
CASES = ("observed", "0.06", "additive_mixed", "author_script")


def controls(pipeline, raw, prior):
    restored, _, fixed = pipeline.correction_with_prior(raw, prior)
    active = additive_mask(pipeline.row.axis.base, raw, prior) & (restored != raw).any(dim=(-2, -1), keepdim=True)
    return {"rf39": restored, "projection": fixed, **censored_outputs(raw, restored, active)}


def clipped_views(clean, identifier, index):
    for case, raw in input_views(clean, identifier, index):
        yield case, raw.clamp(0, 1)


def paired_summary(pooled, candidates=("bound", "vertical"), baseline="rf39"):
    return {"metrics": {method: radiometric_summary(group["rows"]) for method, group in pooled.items()},
            "paired_vertical": paired_vertical_interval(pooled, baseline, candidates)}


def external_replay(run, pipeline, dev, provider=controls, probes=("bound", "vertical"), *,
                    protect_unsaturated=True, baseline="rf39"):
    sources = audited_split(dev)
    clean = load_development(dev, "validation", "cuda")
    kernel = window("cuda")
    base = pipeline.row.axis.base
    author = [np.random.RandomState(seed) for seed in SEEDS]
    variants = defaultdict(lambda: defaultdict(list))
    censored = defaultdict(lambda: defaultdict(list))
    state(run, "inferring_censored_development", frames=len(sources))
    for index, (image, source) in enumerate(zip(clean.split(1), sources, strict=True)):
        identifier = source["decoded_sha256"]
        masks = reference_masks(image)
        views = [("observed", 0, image, None)]
        for seed, rng in zip(SEEDS, author, strict=True):
            views.append(("author_script", seed, generate_author_default(image, rng)[0], None))
            for strength in AMPLITUDES:
                row, col = known_offsets(*image.shape[-2:], strength, f"rf39:{seed}:{identifier}")[0]
                axis = (row[:, None] + col[None, :]).to(image)
                unbounded = image + axis
                clipped = (unbounded < 0) | (unbounded > 1)
                views.append((f"additive_{strength:g}", seed, unbounded.clamp(0, 1), clipped))
        for case, seed, raw, clipped in views:
            prior = propose(raw, base.restorer, base.bias, base.option)
            methods = provider(pipeline, raw, prior)
            bias = base.bias(raw)[0]
            for name in (baseline, *probes):
                output = methods[name]
                uncensored = (raw > 0) & (raw < 1)
                if protect_unsaturated and not torch.equal(output[uncensored], methods[baseline][uncensored]):
                    raise RuntimeError("An uncensored pixel was changed.")
                variants[case][name].append(measure(image, raw, output, bias, masks, kernel, index, identifier, seed))
                if clipped is None:
                    continue
                error = (output - image).square()
                low_texture = masks["low_texture"]
                counts = {"id": identifier, "seed": seed, "low_texture_pixels": int(low_texture.sum()),
                          "censored_low_texture_pixels": int((low_texture & clipped).sum()),
                          "low_texture_se": float(error[low_texture].sum()),
                          "censored_low_texture_se": float(error[low_texture & clipped].sum()),
                          "censored_pixels": int(clipped.sum()), "censored_se": float(error[clipped].sum()),
                          "frame_se": float(error.sum()), "frame_pixels": raw.numel()}
                censored[case][name].append(counts)
    save(run / "infrared-replay.json", variants)
    save(run / "censored-attribution.json", censored)
    return {case: paired_summary({name: {"rows": rows} for name, rows in arms.items()}, probes, baseline)
            for case, arms in variants.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    report = load(parent / "summary.json")
    if report["status"] != "complete":
        raise RuntimeError("RF39 must be complete.")
    state(run, "preparing_censored_recovery_probe")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(parent / "weights/unified.pt", report["checkpoint_sha256"], "cuda")
    external = external_replay(run, pipeline, run.parent / cfg["radiometric_development"])
    for condition in external:
        old = report["infrared_development"][condition]["metrics"]["packed"]
        ref = external[condition]["metrics"]["rf39"]
        if any(abs(ref[k] - old[k]) > 1e-5 if ref[k] is not None and old[k] is not None else ref[k] != old[k]
               for k in ("mean_ssim", "mean_psnr_db", "vertical_edge_worsened_fraction", "low_texture_worsened_fraction")):
            raise RuntimeError(f"RF39 INFRARED replay did not match its saved measurements on {condition}.")
    panels = comparison_panels(parent)
    restoration, parsing, routes = evaluate(run, pipeline.row.axis.base, panels,
                                            lambda _, raw, prior: controls(pipeline, raw, prior), ARMS,
                                            "rf39", ClassCoverageMetrics, view_provider=clipped_views)
    save(run / "thermal-restoration.json", restoration)
    save(run / "thermal-segmentation.json", parsing)
    safe = {case: paired_summary(pooled_rows(restoration, case, ARMS)) for case in CASES}
    save(run / "summary.json", {
        "status": "complete", "stage": "development_only", "checkpoint_sha256": report["checkpoint_sha256"],
        "infrared_development": external, "thermal_clipped_development": safe,
        "thermal_by_domain": {name: {case: {method: radiometric_summary(rows) for method, rows in arms.items()}
                                     for case, arms in cases.items()} for name, cases in restoration.items()},
        "thermal_segmentation": parsing, "routes": routes,
    })
    state(run, "complete", kind="censored_recovery")


if __name__ == "__main__":
    main()
