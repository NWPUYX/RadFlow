"""Evaluate matched semantic sampling on disjoint fixed radiometry outputs."""

import argparse
from pathlib import Path

import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import input_views
from .comparison_runtime import precision
from .gradient_transfer_study import ClassCoverageMetrics
from .study import load, save
from .unified_inference import load_unified
from .unified_risk_study import verify_weights
from .unified_study import add_segmentation, state


@torch.inference_mode()
def score(pipelines, sources, run, panel, view_provider=input_views, conditions=("observed", "0.06"),
          record_source_confusions=False, track_prediction_changes=False):
    if track_prediction_changes and (not record_source_confusions or next(iter(pipelines), None) != "frozen"):
        raise ValueError("Prediction-change counts require a frozen first arm and per-image evidence.")
    metric_type = ClassCoverageMetrics
    if record_source_confusions:
        from .development_protocol_study import ImageScore

        metric_type = ImageScore
    report = {}
    source_index = 0
    for name, (classes, rows) in sources.items():
        state(run, "matched_sampling_review", dataset=name, panel=panel)
        meters = {condition: {arm: metric_type(classes) for arm in pipelines}
                  for condition in conditions}
        changes = ({condition: {arm: [] for arm in pipelines if arm != "frozen"} for condition in conditions}
                   if track_prediction_changes else {})
        for row in rows:
            clean = row["image"][None].cuda().float()
            for condition, raw in view_provider(clean, row["id"], source_index):
                if condition not in meters:
                    continue
                anchor = None
                for arm, pipe in pipelines.items():
                    with precision():
                        corrected, logits = pipe(raw, name)
                    if anchor is None:
                        anchor = corrected
                    elif not torch.equal(anchor, corrected):
                        raise RuntimeError(f"{arm} changed restoration on {panel}/{name}/{row['id']}/{condition}.")
                    add_segmentation(meters[condition][arm], logits, row["label"])
                    if track_prediction_changes:
                        target = row["label"].to(logits.device).reshape(logits.shape[-2:])
                        supported = target != 255
                        current_correct = logits[0].argmax(dim=0) == target
                        if arm == "frozen":
                            anchor_correct = current_correct
                        else:
                            fixed = supported & ~anchor_correct & current_correct
                            harmed = supported & anchor_correct & ~current_correct
                            fixed_classes = target[fixed].long().bincount(minlength=classes).cpu().tolist()
                            harmed_classes = target[harmed].long().bincount(minlength=classes).cpu().tolist()
                            changed = {"fixed": sum(fixed_classes), "harmed": sum(harmed_classes),
                                       "valid": int(supported.sum()), "fixed_by_class": fixed_classes,
                                       "harmed_by_class": harmed_classes}
                            changes[condition][arm].append(changed)
            source_index += 1
        report[name] = {condition: {arm: meter.result() for arm, meter in arms.items()}
                        for condition, arms in meters.items()}
        if record_source_confusions:
            output = {"source_ids": [row["id"] for row in rows],
                      "conditions": {cond: {arm: meter.sources for arm, meter in arms.items()}
                                     for cond, arms in meters.items()}}
            if track_prediction_changes:
                output["prediction_changes"] = changes
            save(run / f"{name}-{panel}-confusions.json", output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    torch.backends.cuda.matmul.allow_tf32 = True
    root = run / "frozen"
    arms = {name: run / name for name in ("uniform", "balanced")}
    regular, balanced = (load(path / "config.json") for path in arms.values())
    if regular.pop("class_uniform_fraction") != 0 or not balanced.pop("class_uniform_fraction") > 0 or regular != balanced:
        raise ValueError("The two arms must vary by the crop sampler alone.")
    selection = [load(path / "splits.json") for path in arms.values()]
    if selection[0] != selection[1]:
        raise ValueError("Checkpoint selection differs between samplers.")
    initial = {arm: load(path / "validation/step-000000.json") for arm, path in arms.items()}
    if initial["uniform"] != initial["balanced"]:
        raise ValueError("The samplers did not use the same initial validation scores.")
    pipelines, selected = {}, {}
    state(run, "starting_matched_sampling_review")
    parent = load(root / "summary.json")
    for name, path in {"frozen": root, **arms}.items():
        report = load(path / "summary.json")
        checkpoint = path / "weights/unified.pt"
        if name != "frozen":
            verify_weights(path, root)
            if report["provenance"]["parent_checkpoint_sha256"] != parent["checkpoint_sha256"]:
                raise ValueError(f"{name} did not use the frozen semantic start.")
        pipelines[name] = load_unified(checkpoint, report["checkpoint_sha256"], "cuda")
        if pipelines[name].evidence_threshold != parent["additive_evidence_threshold"]:
            raise RuntimeError(f"{name} changed the additive-evidence operating point.")
        selected[name] = {key: report[key] for key in ("checkpoint_sha256", "step", "sampled_class_pixels") if key in report}
    evidence = run.parent / cfg["evidence"]
    result = {}
    for panel, path in (("prior_transfer", run.parent / cfg["parent"]), ("new_transfer", evidence)):
        sources = comparison_panels(path)
        for name, (_, rows) in sources.items():
            if {row["id"] for row in rows}.intersection(selection[0][name]["validation"]):
                raise ValueError(f"Selection and matched review overlap in {panel}/{name}.")
        result[panel] = score(pipelines, sources, run, panel)
    radiometry = load(evidence / "summary.json")
    save(run / "summary.json", {
        "status": "complete", "stage": "expanded_development_only", "matched_correction_exact": True,
        "radiometry_and_frozen_cascade_evidence": str(evidence / "summary.json"),
        "radiometry_evidence_parent": radiometry["checkpoint_sha256"], "inherited_veto": "coherence",
        "strong_references_prior_transfer": load(run.parent / cfg["parent"] / "summary.json")["strong_references"],
        "initial": initial, "arms": selected, "panels": result,
    })
    state(run, "complete", kind="semantic_sampling_review")


if __name__ == "__main__":
    main()
