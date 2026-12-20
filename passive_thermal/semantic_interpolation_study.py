"""Test one global interpolation of the semantic tensors in two RadFlow bundles."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import choose_panels
from .censored_recovery_study import external_replay
from .column_correction import digest
from .comparison_runtime import precision
from .metrics import SegmentationMetrics
from .run import save_checkpoint
from .semantic_margin_study import CONDITIONS, validation_panels
from .semantic_sampling_review import score
from .study import load, save
from .unified_inference import load_unified
from .unified_risk_study import compare_strong
from .unified_semantic_study import semantic_key, validation
from .unified_study import add_segmentation, common_segmenter, state
from .weak_additive_study import additional_views


ALPHAS = (0., .25, .5, .75, 1.)


def equal_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            equal_state(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def verify_pair(base, teacher):
    metadata = {"candidate", "provenance", "step"}
    if not equal_state({k: v for k, v in base.items() if k not in metadata},
                       {k: v for k, v in teacher.items() if k not in metadata}):
        raise ValueError("The trained checkpoint changed the radiometric bundle.")
    source, target = base["candidate"], teacher["candidate"]
    if source.keys() != target.keys():
        raise ValueError("The semantic model state schema changed.")
    for key, value in source.items():
        other = target[key]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(f"Incompatible model tensor: {key}")
        if not semantic_key(key) and not equal_state(value, other):
            raise ValueError(f"The trained checkpoint changed a correction tensor: {key}")


def interpolate(source, target, alpha):
    if alpha == 0.:
        return source
    if alpha == 1.:
        return target
    return {key: torch.lerp(value, target[key], alpha)
            if semantic_key(key) and value.is_floating_point() else value
            for key, value in source.items()}


def verified_checkpoint(folder):
    report = load(folder / "summary.json")
    path = folder / "weights/unified.pt"
    if report["status"] != "complete" or digest(path) != report["checkpoint_sha256"]:
        raise ValueError(f"Invalid checkpoint evidence: {folder.name}")
    return report, path, torch.load(path, map_location="cpu", weights_only=True)


def cascade_replay(run, pipe, panels):
    result = {}
    for name, (classes, rows) in panels.items():
        state(run, "frozen_cascade_replay", dataset=name)
        segmenter, sha = common_segmenter(name, classes)
        metrics = {condition: {arm: SegmentationMetrics(classes) for arm in ("raw", "cascade")}
                   for condition in CONDITIONS}
        for index, row in enumerate(rows):
            image = row["image"][None].cuda().float()
            for condition, raw in additional_views(image, row["id"], index):
                if condition not in metrics:
                    continue
                with precision():
                    output = pipe(raw)
                    logits = segmenter(torch.cat((raw, output)))
                for arm, values in zip(("raw", "cascade"), logits.split(1), strict=True):
                    add_segmentation(metrics[condition][arm], values, row["label"])
        result[name] = {"frozen_segmenter_sha256": sha,
                        "metrics": {condition: {arm: meter.result() for arm, meter in arms.items()}
                                    for condition, arms in metrics.items()}}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    state(run, "verifying_shared_radiometry")
    torch.backends.cuda.matmul.allow_tf32 = True
    parent = run.parent / cfg["parent"]
    teacher_root = run.parent / cfg["teacher"]
    base_report, base_path, base = verified_checkpoint(parent)
    fine_report, fine_path, fine = verified_checkpoint(teacher_root / "teacher")
    evidence = load(teacher_root / "summary.json")
    base_sha, fine_sha = (report["checkpoint_sha256"] for report in (base_report, fine_report))
    if (evidence["status"] != "complete" or not evidence["matched_correction_exact"]
            or evidence["arms"]["frozen"]["checkpoint_sha256"] != base_sha
            or evidence["arms"]["teacher"]["checkpoint_sha256"] != fine_sha
            or fine["provenance"]["parent_checkpoint_sha256"] != base_sha):
        raise ValueError("The teacher treatment lacks matched checkpoint evidence.")
    verify_pair(base, fine)
    split_path = run.parent / cfg["validation_splits"]
    if load(split_path) != load(teacher_root / "teacher/splits.json"):
        raise ValueError("The interpolation must reuse the prespecified checkpoint selection images.")
    selection = validation_panels(split_path)
    selection_ids = {name: {row["id"] for row in rows} for name, (_, rows) in selection.items()}
    base_pipe = load_unified(base_path, base_sha, "cuda")
    trials = {}
    for alpha in ALPHAS:
        state(run, "selecting_single_interpolation", alpha=alpha)
        base_pipe.candidate.load_state_dict(interpolate(base["candidate"], fine["candidate"], alpha), strict=True)
        metrics = validation(base_pipe, selection, conditions=CONDITIONS, clip=True)
        trials[alpha] = {"conditions": metrics, "mean_miou": mean(v for domain in metrics.values()
                                                                 for v in domain.values())}
    alpha = max(ALPHAS, key=lambda value: (trials[value]["mean_miou"], -value))
    save(run / "calibration.json", {"selection_splits_sha256": digest(split_path), "alpha": alpha, "trials": trials})
    provenance = {**base["provenance"], "parent_checkpoint_sha256": base_sha,
                  "semantic_interpolation_source_sha256": digest(Path(__file__)),
                  "semantic_interpolation_config_sha256": digest(run / "config.json"),
                  "semantic_interpolation": {"alpha": alpha, "base_sha256": base_sha, "teacher_sha256": fine_sha}}
    selected_path = run / "weights/unified.pt"
    save_checkpoint({**base, "provenance": provenance,
                     "candidate": interpolate(base["candidate"], fine["candidate"], alpha)}, selected_path)
    sha = digest(selected_path)
    base_pipe.candidate.load_state_dict(base["candidate"], strict=True)
    chosen = load_unified(selected_path, sha, "cuda")
    pipes = {"rf48": base_pipe, "rf51": load_unified(fine_path, fine_sha, "cuda"), "rf52": chosen}

    def radiometric_outputs(_, raw, prior):
        reference = base_pipe.correction_with_prior(raw, prior)[0]
        result = chosen.correction_with_prior(raw, prior)[0]
        if not torch.equal(reference, result):
            raise RuntimeError("Interpolation changed matched INFRARED restoration.")
        return {"packed": reference, "interpolated": result}

    infrared = external_replay(run, chosen, run.parent / cfg["radiometric_development"], radiometric_outputs,
                               probes=("interpolated",), protect_unsaturated=False, baseline="packed")
    saved_panels = cfg["thermal_panels"]
    reference_folder = run.parent / cfg["reference_folder"]
    reference_cfg = load(reference_folder / "config.json")
    if reference_cfg["thermal_panels"] != saved_panels:
        raise ValueError("Matched external reference results do not use these cohorts.")
    prior_references = load(reference_folder / "summary.json")["development"]
    gate_calibration = load(run.parent / cfg["gate_calibration"])
    long_column_selection = load(parent / "selection-splits.json")
    excluded = {name: selection_ids[name] | set(gate_calibration[name]["source_ids"])
                | set(long_column_selection[name]) for name in selection}
    fresh = choose_panels(run, cfg, excluded)
    panels = {label: comparison_panels(run.parent / folder) for label, folder in saved_panels.items()}
    panels["held_out"] = fresh
    results = {}
    for label, panel in panels.items():
        for name, (_, rows) in panel.items():
            if selection_ids[name].intersection(row["id"] for row in rows):
                raise ValueError(f"Selection leaks into report panel {label}/{name}.")
        results[label] = {"segmentation": score(pipes, panel, run, label, additional_views, CONDITIONS)}
        if label in prior_references:
            results[label]["strong_reference_observed"] = prior_references[label]["strong_reference_observed"]
        else:
            results[label]["strong_reference_observed"] = {
                name: {"model": row["model"], "miou": row["miou"]["observed"]}
                for name, row in compare_strong(panel, run).items()
            }
    result = {"status": "complete", "stage": "development_only", "checkpoint_sha256": sha,
              "provenance": provenance, "alpha": alpha, "matched_correction_exact": True,
              "infrared_development": infrared, "development": results,
              "frozen_cascade_held_out": cascade_replay(run, chosen, fresh),
              "inherited_guard_and_cascade_evidence": str(parent / "summary.json")}
    save(run / "summary.json", result)
    state(run, "complete", kind="semantic_interpolation", alpha=alpha)


if __name__ == "__main__":
    main()
