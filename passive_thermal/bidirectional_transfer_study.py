"""Freeze RF38 and compare the one checkpoint on distinct development sources."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .axis_attribution_study import OUTPUTS, choose_panels, evaluate, input_views, measure, radiometric_summary
from .axis_frequency import lowpass
from .blend_axis_study import paired_vertical_interval
from .column_correction import digest, load_development, window
from .column_gradient_study import controls as rf38_controls
from .comparison_restoration import RF06, make_model
from .data import known_offsets
from .gain_eval import reference_masks
from .gradient_transfer_study import ClassCoverageMetrics
from .public_destripe import generate_author_default
from .run import save_checkpoint
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms, projection, propose
from .unified_risk_study import compare_strong
from .unified_study import COMPARISON, DATASETS, state


ARMS = ("packed", "previous", "projection", *OUTPUTS[-3:])
SEEDS = (42, 1211, 3007)
AMPLITUDES = (.006, .012, .02, .06)


def audited_split(dev):
    manifest = load(dev / "data.json")
    validation = {row["decoded_sha256"] for row in manifest["validation"]}
    training = {row["decoded_sha256"] for row in manifest["train"]}
    official_path = Path(manifest["official_test_manifest"])
    official = {row["clean"]["decoded_sha256"] for row in load(official_path)["pairs"]}
    if len(validation) != len(manifest["validation"]) or validation & (training | official):
        raise RuntimeError("INFRARED development overlap.")
    return manifest["validation"]


def restoration_development(run, dev, packed, previous):
    sources = audited_split(dev)
    clean = load_development(dev, "validation", "cuda")
    ascnet = make_model("ascnet", COMPARISON / "assets").cuda().eval()
    state(run, "matching_ascnet_development", frames=len(sources))
    kernel = window("cuda")
    base = previous.row.axis.base
    author_streams = [np.random.RandomState(seed) for seed in SEEDS]
    measured = defaultdict(lambda: defaultdict(list))
    for index, (image, source) in enumerate(zip(clean.split(1), sources, strict=True)):
        source_id = source["decoded_sha256"]
        masks = reference_masks(image)
        views = [("observed", 0, image)]
        for seed, rng in zip(SEEDS, author_streams, strict=True):
            views.append(("author_script", seed, generate_author_default(image, rng)[0]))
            for strength in AMPLITUDES:
                row, col = known_offsets(*image.shape[-2:], strength, f"rf39:{seed}:{source_id}")[0]
                observed = (image + (row[:, None] + col[None, :]).to(image)).clamp(0, 1)
                views.append((f"additive_{strength:g}", seed, observed))
        for case, seed, raw in views:
            prior = propose(raw, base.restorer, base.bias, base.option)
            results = {"packed": packed.correction_with_prior(raw, prior)[0],
                       "previous": previous.correction_with_prior(raw, prior)[0],
                       "ascnet": ascnet(raw),
                       "rf19": prior, "projection": projection(raw).clamp(0, 1), "identity": raw}
            bias = base.bias(raw.clamp(0, 1))[0]
            for name, output in results.items():
                row = measure(image, raw, output, bias, masks, kernel, index, source_id, seed)
                col, _ = axis_terms(output.clamp(0, 1) - image)
                row["longwave_column_rmse_dn"] = float(lowpass(col, 6).square().mean().sqrt() * 255)
                measured[case][name].append(row)
    save(run / "infrared-development.json", measured)
    return {
        case: {
            "metrics": {name: {
                **radiometric_summary(rows),
                "longwave_column_rmse_dn": float(np.mean([row["longwave_column_rmse_dn"] for row in rows])),
            } for name, rows in methods.items()},
            "vertical_edge_paired": paired_vertical_interval(
                {name: {"rows": rows} for name, rows in methods.items()}, "previous", ("packed", "ascnet", "rf19")),
        } for case, methods in measured.items()
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    anchor = run.parent / cfg["parent"]
    chosen = run.parent / cfg["column_evidence"] / "summary.json"
    measured = load(chosen)
    prior = load(anchor / "summary.json")
    source = anchor / "weights/unified.pt"
    parent_sha = digest(source)
    if (measured["status"] != "complete" or prior["status"] != "complete" or
            measured["checkpoint_sha256"] != parent_sha or prior["checkpoint_sha256"] != parent_sha):
        raise RuntimeError("The selected RF38 operator and the prior checkpoint differ.")
    for panel in measured["panels"].values():
        for case in ("0.06", "additive_mixed"):
            if any(domain["column_plain"]["vertical_edge_worsened_fraction"] >= .08
                   for domain in panel["restoration"][case]["by_domain"].values()):
                raise RuntimeError("RF38 column estimator must meet the development requirement before freezing.")
    state(run, "packing_bidirectional_correction")
    torch.backends.cuda.matmul.allow_tf32 = True
    payload = torch.load(source, map_location="cpu", weights_only=True)
    provenance = {**prior["provenance"], "parent_checkpoint_sha256": parent_sha,
                  "bidirectional_source_sha256": digest(Path(__file__).with_name("bidirectional_radflow.py")),
                  "column_evidence_sha256": digest(chosen), "study_source_sha256": digest(Path(__file__)),
                  "configuration_sha256": digest(run / "config.json")}
    target = run / "weights/unified.pt"
    save_checkpoint({**payload, "provenance": provenance, "column_gradient": "transpose_row_v1"}, target)
    target_sha = digest(target)
    packed = load_unified(target, target_sha, "cuda")
    previous = load_unified(source, parent_sha, "cuda")
    held = [load(run / path) for path in cfg["additional_exclusions"]]
    panels = choose_panels(run, cfg, {
        name: {identifier for data in held for key in ("source_ids", "validation") for identifier in data[name].get(key, [])}
        for name in DATASETS
    })
    base = previous.row.axis.base
    for name, (_, rows) in panels.items():
        row = rows[0]
        clean = row["image"][None].cuda().float()
        for case, raw in input_views(clean, row["id"], 0):
            prior_input = propose(raw, base.restorer, base.bias, base.option)
            restored, _ = packed(raw, name)
            reference = rf38_controls(previous, raw, prior_input)["column_plain"]
            if not torch.equal(restored, reference) or not torch.equal(packed(raw), restored):
                raise RuntimeError(f"Frozen bidirectional output mismatch for {name}/{case}.")

    def methods(_, raw, prior_input):
        corrected, _, projected = packed.correction_with_prior(raw, prior_input)
        return {"packed": corrected, "previous": previous.correction_with_prior(raw, prior_input)[0],
                "projection": projected}

    restoration, semantic, routes = evaluate(run, packed.row.axis.base, panels, methods, ARMS,
                                             "packed", ClassCoverageMetrics)
    save(run / "restoration-development.json", restoration)
    save(run / "segmentation-development.json", semantic)
    external = restoration_development(run, run.parent / cfg["radiometric_development"], packed, previous)
    del packed, previous
    torch.cuda.empty_cache()
    references = compare_strong(panels, run)
    pooled = {
        case: {name: radiometric_summary([r for data in restoration.values() for r in data[case][name]])
               for name in ARMS} for case in ("observed", "0.06", "additive_mixed", "author_script")
    }
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": target_sha,
                               "step": payload["step"], "provenance": provenance, "thermal_restoration": pooled,
                               "thermal_domain_safety": {
                                   name: {case: {method: radiometric_summary(rows) for method, rows in arms.items()}
                                          for case, arms in cases.items()} for name, cases in restoration.items()},
                               "segmentation_and_cascade": semantic, "routes": routes,
                               "strong_references": references, "infrared_development": external})
    state(run, "complete", kind="bidirectional_transfer")


if __name__ == "__main__":
    main()
