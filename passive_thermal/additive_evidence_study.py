"""Compare a calibrated additive-stripe veto against a learned confidence veto."""

import argparse
from pathlib import Path

import torch

from .additive_evidence import coherent_axis_evidence, reject_additive
from .axis_attribution_study import OUTPUTS, choose_panels, evaluate, radiometric_summary
from .blend_axis_study import paired_vertical_interval
from .data import known_offsets
from .gradient_transfer_study import ClassCoverageMetrics
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import propose
from .unified_study import DATASETS, choose_rows, rows_for, state


CONTROLS = ("rf35", "probability", "coherence", "projection", *OUTPUTS[-3:])
INTENSITIES = (.006, .012, .020)


def calibration_panels(run, cfg):
    records = [load(run.parent / name / "splits.json") for name in cfg["exclude_panels"]]
    calibration = {}
    for index, name in enumerate(DATASETS):
        _, rows = rows_for(name, "val")
        blocked = {
            source for record in records
            for key in ("validation", "calibration", "diagnostic_ids", "source_ids")
            if isinstance(record[name].get(key), list)
            for source in record[name][key]
        }
        eligible = [row for row in rows if row["id"] not in blocked]
        selected = choose_rows(eligible, cfg["calibration_per_domain"], cfg["calibration_seed"] + index)
        if len(selected) != cfg["calibration_per_domain"]:
            raise ValueError(f"Insufficient unused calibration inputs in {name}.")
        calibration[name] = selected
    save(run / "calibration.json", {
        name: {"source_ids": [row["id"] for row in rows]} for name, rows in calibration.items()
    })
    return calibration


def comparison_panels(root):
    splits = load(root / "splits.json")
    panels = {}
    for name in DATASETS:
        manifest, rows = rows_for(name, "val")
        index = {row["id"]: row for row in rows}
        panels[name] = (manifest.classes, [index[source] for source in splits[name]["source_ids"]])
    return panels


def learned_evidence(pipeline, raw, prior):
    p = pipeline.candidate.classify(raw, prior).softmax(dim=1)
    confidence = p[:, 1:].sum(dim=1)
    active = (confidence > pipeline.candidate.threshold) & (p[:, 1] >= p[:, 2])
    return active.view(-1, 1, 1, 1), confidence


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    report = load(parent / "summary.json")
    if report["status"] != "complete":
        raise RuntimeError("RF35 must be complete.")
    torch.backends.cuda.matmul.allow_tf32 = True
    state(run, "calibrating_additive_evidence")
    pipeline = load_unified(parent / "weights/unified.pt", report["checkpoint_sha256"], "cuda")
    base = pipeline.row.axis.base
    calibration = calibration_panels(run, cfg)
    negative_scores = {}
    thresholds = {"probability": float(base.candidate.threshold), "coherence": 0.}
    for name, rows in calibration.items():
        negative_scores[name] = []
        for row in rows:
            raw = row["image"][None].cuda().float()
            prior = propose(raw, base.restorer, base.bias, base.option)
            _, confidence = learned_evidence(base, raw, prior)
            scores = {"probability": float(confidence[0]), "coherence": float(coherent_axis_evidence(raw)[0])}
            negative_scores[name].append({"id": row["id"], **scores})
            for method, score in scores.items():
                thresholds[method] = max(thresholds[method], score)
    save(run / "calibration-scores.json", {"thresholds": thresholds, "observed": negative_scores})

    def controls(_, raw, prior):
        restored, _, fixed = pipeline.correction_with_prior(raw, prior)
        active, confidence = learned_evidence(base, raw, prior)
        return {
            "rf35": restored,
            "probability": reject_additive(raw, restored, active, confidence, thresholds["probability"]),
            "coherence": reject_additive(raw, restored, active, coherent_axis_evidence(raw), thresholds["coherence"]),
            "projection": fixed,
        }

    fresh = choose_panels(run, cfg, {
        name: [row["id"] for row in rows] for name, rows in calibration.items()
    })
    panels = {"prior_transfer": comparison_panels(parent), "new_transfer": fresh}
    result = {}
    weak = {}
    for panel, inputs in panels.items():
        restoration, parsing, routes = evaluate(run, base, inputs, controls, CONTROLS, "rf35", ClassCoverageMetrics)
        save(run / f"{panel}-restoration.json", restoration)
        save(run / f"{panel}-segmentation.json", parsing)
        result[panel] = {}
        for condition in ("observed", "0.06", "additive_mixed", "author_script"):
            pooled = {method: [row for cases in restoration.values() for row in cases[condition][method]]
                      for method in CONTROLS}
            result[panel][condition] = {
                "pooled": {method: radiometric_summary(rows) for method, rows in pooled.items()},
                "by_domain": {name: {method: radiometric_summary(rows) for method, rows in cases[condition].items()}
                              for name, cases in restoration.items()},
                "paired_safety": paired_vertical_interval(
                    {method: {"rows": rows} for method, rows in pooled.items()}, "rf35", ("probability", "coherence")),
            }
        result[panel]["semantic"] = parsing
        result[panel]["routes"] = routes
        state(run, f"weak_additive_{panel}")
        weak[panel] = {}
        for name, (_, images) in inputs.items():
            weak[panel][name] = {}
            for strength in INTENSITIES:
                rows = []
                for image in images:
                    clean = image["image"][None].cuda().float()
                    row, column = known_offsets(
                        *clean.shape[-2:], strength, f"paper-comparison:{image['id']}"
                    )[0]
                    raw = clean + (row[:, None] + column[None, :]).to(clean)
                    prior = propose(raw, base.restorer, base.bias, base.option)
                    methods = controls(base, raw, prior)
                    rows.append({
                        "id": image["id"],
                        **{method: {"changed": not torch.equal(value, raw),
                                    "mse": float((clean - value.clamp(0, 1)).square().mean())}
                           for method, value in methods.items() if method != "projection"},
                    })
                weak[panel][name][str(strength)] = rows
    save(run / "weak-additive.json", weak)
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": report["checkpoint_sha256"],
                               "thresholds": thresholds, "panels": result})
    state(run, "complete", kind="additive_evidence")


if __name__ == "__main__":
    main()
