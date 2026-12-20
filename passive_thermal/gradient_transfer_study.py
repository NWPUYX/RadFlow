"""Freeze the RF34 correction package and test transfer to a new development panel."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .axis_attribution_study import OUTPUTS, choose_panels, evaluate, pooled_rows, radiometric_summary
from .blend_axis_study import BoundaryMetrics, paired_vertical_interval
from .column_correction import digest
from .gradient_row_study import controls as reference_controls
from .run import save_checkpoint
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import propose
from .unified_risk_study import compare_strong
from .unified_study import DATASETS, rows_for, state


PROBES = ("rf33", "frozen_rf34", "projection", *OUTPUTS[-3:])
CONDITIONS = ("observed", "0.06", "additive_mixed", "author_script")


class ClassCoverageMetrics(BoundaryMetrics):
    def result(self, report_without_background=False):
        return {**super().result(report_without_background),
                "ground_truth_pixels_by_id": self.confusion.sum(dim=1).tolist(),
                "predicted_pixels_by_id": self.confusion.sum(dim=0).tolist()}


def training_exposure():
    summary = {}
    for name in DATASETS:
        manifest, rows = rows_for(name, "train")
        counts = np.zeros(manifest.classes, dtype=np.int64)
        presence = np.zeros_like(counts)
        for row in rows:
            target = row["label"].numpy().reshape(-1)
            tally = np.bincount(target[target != 255], minlength=manifest.classes)
            counts += tally
            presence += tally > 0
        summary[name] = {"source_count": len(rows), "pixel_count_by_id": counts.tolist(),
                         "source_count_by_id": presence.tolist(),
                         "pixel_fraction_by_id": (counts / max(1, counts.sum())).tolist()}
    return summary


def absolute_safety(records, condition, region):
    rng = np.random.default_rng(351211)
    boots = []
    result = {}
    for name, cases in records.items():
        grouped = {}
        for row in cases[condition]["frozen_rf34"]:
            counts = grouped.setdefault(row["source_position"], [0, 0])
            counts[0] += row[region]["worsened_pixels"]
            counts[1] += row[region]["pixels"]
        values = np.asarray(list(grouped.values()), dtype=np.int64)
        supported = values[:, 1].sum()
        samples = rng.integers(len(values), size=(4000, len(values)))
        replicate = values[samples].sum(axis=1)
        boots.append(replicate)
        result[name] = {"source_count": len(values), "fraction": float(values[:, 0].sum() / max(1, supported)),
                        "interval_95": np.quantile(replicate[:, 0] / replicate[:, 1].clip(1), (.025, .975)).tolist()}
    pooled = np.sum(boots, axis=0)
    result["pooled_interval_95"] = np.quantile(pooled[:, 0] / pooled[:, 1].clip(1), (.025, .975)).tolist()
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    parent_report = load(parent / "summary.json")
    earlier = run.parent / cfg["evidence"] / "summary.json"
    evidence = load(earlier)
    if evidence["status"] != "complete" or evidence["checkpoint_sha256"] != parent_report["checkpoint_sha256"]:
        raise RuntimeError("The selected RF34 arm and RF33 weight manifest differ.")
    torch.backends.cuda.matmul.allow_tf32 = True
    state(run, "packing_frozen_gradient")
    checkpoint = parent / "weights/unified.pt"
    if digest(checkpoint) != parent_report["checkpoint_sha256"]:
        raise RuntimeError("RF33 weight digest changed.")
    base_payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sources = {name: digest(Path(__file__).with_name(name)) for name in ("gradient_row.py", "gradient_row_study.py")}
    provenance = {**parent_report["provenance"], "parent_checkpoint_sha256": parent_report["checkpoint_sha256"],
                  "configuration_sha256": digest(run / "config.json"), "study_source_sha256": digest(Path(__file__)),
                  "gradient_row_sources": sources, "gradient_evidence_sha256": digest(earlier)}
    assembled = run / "weights/unified.pt"
    save_checkpoint({**base_payload, "gradient_row_strength": 1.0, "provenance": provenance}, assembled)
    sha = digest(assembled)
    pipeline = load_unified(assembled, sha, "cuda")
    panels = choose_panels(run, cfg)
    for name, (_, images) in panels.items():
        original = images[0]["image"][None].cuda().float()
        axis = torch.linspace(-.06, .06, original.size(-2), device="cuda").view(1, 1, -1, 1)
        observation = original + axis
        base = pipeline.row.axis.base
        prior = propose(observation, base.restorer, base.bias, base.option)
        expected = reference_controls(pipeline.row, observation, prior)["derivative_100"]
        restored, _ = pipeline(observation, name)
        if not torch.equal(restored, expected) or not torch.equal(pipeline(observation), expected):
            raise RuntimeError(f"Frozen RF34 differs from the selected arm or shared inference on {name}.")

    def controls(_, raw, prior):
        restored, initial, fixed = pipeline.correction_with_prior(raw, prior)
        return {"frozen_rf34": restored, "rf33": initial, "projection": fixed}

    data, parsing, routes = evaluate(run, pipeline.row.axis.base, panels, controls, PROBES,
                                     "frozen_rf34", ClassCoverageMetrics)
    save(run / "restoration-development.json", data)
    save(run / "segmentation-development.json", parsing)
    del pipeline
    torch.cuda.empty_cache()
    references = compare_strong(panels, run)
    state(run, "measuring_training_class_exposure")
    exposure = training_exposure()
    pooled = {condition: pooled_rows(data, condition, PROBES) for condition in CONDITIONS}
    safety = {condition: {region: absolute_safety(data, condition, region)
                          for region in ("vertical_edge", "low_texture")} for condition in ("0.06", "additive_mixed")}
    save(run / "summary.json", {"status": "complete", "stage": "expanded_development_only",
                               "checkpoint_sha256": sha, "provenance": provenance, "routes": routes,
                               "training_class_exposure": exposure, "strong_references": references,
                               "semantic_conditions": parsing, "absolute_safety": safety,
                               "paired_safety": {name: paired_vertical_interval(pooled[name], "rf33", ("frozen_rf34",))
                                                 for name in ("0.06", "additive_mixed")},
                               "radiometry": {condition: {name: radiometric_summary(rows["rows"]) for name, rows in values.items()}
                                              for condition, values in pooled.items()}})
    state(run, "complete", kind="frozen_gradient_transfer")


if __name__ == "__main__":
    main()
