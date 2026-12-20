"""Check whether corroborated horizontal support improves saturated recovery."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import OUTPUTS, evaluate, pooled_rows, radiometric_summary
from .axis_refinement import additive_mask
from .censored_recovery import censored_outputs
from .censored_recovery_study import CASES, clipped_views, external_replay, paired_summary
from .gradient_transfer_study import ClassCoverageMetrics
from .study import load, save
from .unified_inference import load_unified
from .unified_study import state


PROBES = ("vertical", "cross_fill", "dominant_axis")
ARMS = ("rf39", *PROBES, "projection", *OUTPUTS[-3:])


def controls(pipeline, raw, prior):
    restored, _, fixed = pipeline.correction_with_prior(raw, prior)
    active = additive_mask(pipeline.row.axis.base, raw, prior) & (restored != raw).any(dim=(-2, -1), keepdim=True)
    results = censored_outputs(raw, restored, active, directional=True)
    return {"rf39": restored, "projection": fixed, **results}


def saturation_interval(measurements, region, arms):
    interval = {}
    for name in arms:
        rows = measurements[name]
        source_ids = sorted({row["source_position"] for row in rows})
        counts = np.array([[sum(row[region][key] for row in rows if row["source_position"] == source)
                            for key in ("worsened_pixels", "pixels")] for source in source_ids])
        sampled = np.random.default_rng(41211).integers(len(counts), size=(4000, len(counts)))
        bootstrap = counts[sampled].sum(axis=1)
        interval[name] = {
            "pooled_interval_95": np.quantile(bootstrap[:, 0] / bootstrap[:, 1].clip(1), (.025, .975)).tolist(),
            "seed_fractions": {
                str(seed): float(sum(row[region]["worsened_pixels"] for row in rows if row["seed"] == seed) /
                                 max(1, sum(row[region]["pixels"] for row in rows if row["seed"] == seed)))
                for seed in sorted({row["seed"] for row in rows})
            },
        }
    return interval


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    evidence = load(run.parent / cfg["saturation_evidence"] / "summary.json")
    report = load(parent / "summary.json")
    if (report["status"] != "complete" or evidence["status"] != "complete" or
            evidence["checkpoint_sha256"] != report["checkpoint_sha256"]):
        raise RuntimeError("RF39 weight must match the completed RF40 study.")
    state(run, "preparing_directional_recovery_probe")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(parent / "weights/unified.pt", report["checkpoint_sha256"], "cuda")
    trials = external_replay(run, pipeline, run.parent / cfg["radiometric_development"], controls, PROBES)
    external_frames = load(run / "infrared-replay.json")
    for case, scores in trials.items():
        for arm in ("rf39", "vertical"):
            expected = evidence["infrared_development"][case]["metrics"][arm]
            actual = scores["metrics"][arm]
            if any(abs(actual[k] - expected[k]) > 1e-5 if actual[k] is not None and expected[k] is not None
                   else actual[k] != expected[k] for k in ("mean_psnr_db", "mean_ssim",
                                                            "vertical_edge_worsened_fraction",
                                                            "low_texture_worsened_fraction", "exact_input_frames")):
                raise RuntimeError(f"RF40 replay mismatch in {case}/{arm}.")
        for region in ("vertical_edge", "low_texture"):
            scores[f"{region}_source_interval"] = saturation_interval(external_frames[case], region, ("rf39", *PROBES))

    results = {}
    for panel, source in cfg["thermal_panels"].items():
        panels = comparison_panels(run.parent / source)
        restoration, semantics, routes = evaluate(run, pipeline.row.axis.base, panels,
                                                  lambda _, raw, prior: controls(pipeline, raw, prior), ARMS,
                                                  "rf39", ClassCoverageMetrics, view_provider=clipped_views)
        save(run / f"{panel}-restoration.json", restoration)
        save(run / f"{panel}-semantic.json", semantics)
        results[panel] = {"pooled": {case: paired_summary(pooled_rows(restoration, case, ARMS), PROBES) for case in CASES},
                          "by_domain": {name: {case: {method: radiometric_summary(rows) for method, rows in arms.items()}
                                               for case, arms in cases.items()} for name, cases in restoration.items()},
                          "semantics": semantics, "routes": routes}
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": report["checkpoint_sha256"],
                               "infrared_development": trials, "thermal_clipped_development": results})
    state(run, "complete", kind="directional_recovery")


if __name__ == "__main__":
    main()
