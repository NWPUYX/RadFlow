"""Pack RF41 and probe independent evidence on weakly perturbed identity routes."""

import argparse
from pathlib import Path

import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import OUTPUTS, evaluate, input_views, pooled_rows, radiometric_summary
from .censored_recovery_study import external_replay, paired_summary
from .column_correction import digest
from .data import known_offsets
from .directional_recovery_study import controls as rf41_controls, saturation_interval
from .gradient_transfer_study import ClassCoverageMetrics
from .run import save_checkpoint
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import propose
from .unified_study import DATASETS, rows_for, state
from .weak_additive import dual_coherence, weak_adjustments


PROBES = ("saturation", "weak_050", "weak_100")
ARMS = ("rf39", *PROBES, "projection", *OUTPUTS[-3:])
CASES = ("observed", "0.006", "0.06", "additive_mixed", "author_script")


def calibrated_threshold(run, path):
    splits = load(path)
    scores = {}
    for name in DATASETS:
        _, rows = rows_for(name, "val")
        chosen = {row["id"]: row for row in rows}
        scores[name] = {key: float(dual_coherence(chosen[key]["image"][None].cuda().float())[0])
                        for key in splits[name]["source_ids"]}
    threshold = max(value for domain in scores.values() for value in domain.values()) + .5
    save(run / "clean-calibration.json", {"threshold_dn": threshold, "score_dn": scores})
    return threshold


def additional_views(clean, key, index):
    yield from ((case, raw.clamp(0, 1)) for case, raw in input_views(clean, key, index))
    row, column = known_offsets(*clean.shape[-2:], .006, f"paper-comparison:{key}")[0]
    yield "0.006", (clean + (row[:, None] + column[None, :]).to(clean)).clamp(0, 1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    selected = run.parent / cfg["censor_evidence"] / "summary.json"
    report = load(parent / "summary.json")
    evidence = load(selected)
    checkpoint = parent / "weights/unified.pt"
    sha = digest(checkpoint)
    if (report["status"] != "complete" or evidence["status"] != "complete" or
            sha != report["checkpoint_sha256"] or sha != evidence["checkpoint_sha256"]):
        raise RuntimeError("Selected saturation evidence differs from the frozen RF39 checkpoint.")
    state(run, "packing_directional_saturation")
    torch.backends.cuda.matmul.allow_tf32 = True
    provenance = {**report["provenance"], "parent_checkpoint_sha256": sha,
                  "censored_recovery_sources": {name: digest(Path(__file__).with_name(name))
                                                for name in ("censor_aware_radflow.py", "censored_recovery.py")},
                  "saturation_evidence_sha256": digest(selected)}
    weights = run / "weights/unified.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    save_checkpoint({**payload, "censored_recovery": "dominant_axis_v1", "provenance": provenance}, weights)
    target_sha = digest(weights)
    packed = load_unified(weights, target_sha, "cuda")
    previous = load_unified(checkpoint, sha, "cuda")
    base = packed.row.axis.base
    calibration = run / cfg["calibration"]
    threshold = calibrated_threshold(run, calibration)

    def controls(_, raw, prior):
        corrected, _, fixed = packed.correction_with_prior(raw, prior)
        result = weak_adjustments(base, raw, prior, corrected, threshold)
        return {"rf39": previous.correction_with_prior(raw, prior)[0], "saturation": corrected,
                "projection": fixed, **result}

    panels = {name: comparison_panels(run.parent / folder) for name, folder in cfg["thermal_panels"].items()}
    banned = load(calibration)
    for panel, inputs in panels.items():
        for name, (_, rows) in inputs.items():
            if {row["id"] for row in rows}.intersection(banned[name]["source_ids"]):
                raise ValueError(f"Calibration overlaps {panel}/{name}.")
            row = rows[0]
            clean = row["image"][None].cuda().float()
            for case, raw in additional_views(clean, row["id"], 0):
                prior = propose(raw, base.restorer, base.bias, base.option)
                restored, _ = packed(raw, name)
                expected = rf41_controls(previous, raw, prior)["dominant_axis"]
                if not torch.equal(restored, expected) or not torch.equal(restored, packed(raw)):
                    raise RuntimeError(f"Frozen saturation arm mismatch in {panel}/{name}/{case}.")

    external = external_replay(run, packed, run.parent / cfg["radiometric_development"],
                               controls, PROBES, protect_unsaturated=False)
    raw_external = load(run / "infrared-replay.json")
    for case, scores in external.items():
        expected = evidence["infrared_development"][case]["metrics"]["dominant_axis"]
        actual = scores["metrics"]["saturation"]
        if any(abs(actual[k] - expected[k]) > 1e-5 if actual[k] is not None and expected[k] is not None
               else actual[k] != expected[k] for k in ("mean_psnr_db", "mean_ssim",
                                                       "vertical_edge_worsened_fraction",
                                                       "low_texture_worsened_fraction", "exact_input_frames")):
            raise RuntimeError(f"RF41 saturated recovery replay mismatch in {case}.")
        for region in ("vertical_edge", "low_texture"):
            scores[f"{region}_source_interval"] = saturation_interval(raw_external[case], region, ("rf39", *PROBES))

    semantics = {}
    for panel, inputs in panels.items():
        restoration, scoring, routes = evaluate(run, base, inputs, controls, ARMS, "saturation",
                                                 ClassCoverageMetrics, view_provider=additional_views,
                                                 semantic_conditions=("observed", "0.006", "0.06"))
        save(run / f"{panel}-restoration.json", restoration)
        save(run / f"{panel}-semantic.json", scoring)
        semantics[panel] = {"pooled": {case: paired_summary(pooled_rows(restoration, case, ARMS), PROBES) for case in CASES},
                            "by_domain": {name: {case: {method: radiometric_summary(rows) for method, rows in modes.items()}
                                                 for case, modes in methods.items()} for name, methods in restoration.items()},
                            "semantics": scoring, "routes": routes}
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": target_sha,
                               "probe_base_checkpoint_sha256": sha, "step": payload["step"],
                               "provenance": provenance, "weak_evidence_threshold_dn": threshold,
                               "infrared_development": external, "thermal_clipped_development": semantics})
    state(run, "complete", kind="weak_additive_probe")


if __name__ == "__main__":
    main()
