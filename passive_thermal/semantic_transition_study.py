"""Calibrate which frozen ranking proposals improve pooled class IoU."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .column_correction import digest
from .comparison_runtime import precision
from .development_protocol_study import ImageScore, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_guarded_interpolation import CONDITIONS, select
from .semantic_interpolation_study import equal_state, verified_checkpoint, verify_pair
from .semantic_margin_study import validation_panels
from .semantic_normalization_study import training_sources
from .semantic_transition_radflow import ranking_views, retain_supported
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, add_segmentation, rows_for, state


SOURCE = Path(__file__).with_name("semantic_transition_radflow.py")
CALIBRATION_CASES = ("observed", "0.06")
ARMS = ("frozen", "ranked", "guarded")


def mean_iou(confusion):
    hits = np.diagonal(confusion, axis1=-2, axis2=-1)
    union = confusion.sum(axis=-1) + confusion.sum(axis=-2) - hits
    return (hits / np.maximum(union, 1)).sum(axis=-1) / np.maximum((union > 0).sum(axis=-1), 1)


def choose_transitions(original, proposals, frame_support, min_sources):
    """Greedily accept swaps improving both empirical mIoUs, updating pooled counts."""
    classes = original.shape[-1]
    table = np.zeros((classes, classes), dtype=bool)
    current = original.copy()
    current_score = mean_iou(current)
    remaining = [tuple(pair) for pair in np.argwhere((frame_support >= min_sources).all(axis=0))
                 if pair[0] != pair[1]]
    chosen = []
    while remaining:
        candidates = np.repeat(current[None], len(remaining), axis=0)
        for n, (old, new) in enumerate(remaining):
            values = proposals[:, old, new]
            candidates[n, :, :, old] -= values
            candidates[n, :, :, new] += values
        improvement = mean_iou(candidates) - current_score
        eligible = (improvement > 1e-12).all(axis=1)
        if not eligible.any():
            break
        joint = np.where(eligible, .6 * improvement[:, 0] + .4 * improvement[:, 1], -np.inf)
        best = int(joint.argmax())
        old, new = remaining.pop(best)
        table[old, new] = True
        current = candidates[best]
        current_score = mean_iou(current)
        chosen.append({"from": int(old), "to": int(new), "gain_by_condition": improvement[best].tolist()})
    return torch.from_numpy(table), chosen, current_score.tolist()


@torch.inference_mode()
def collect(ranker, domain, classes, rows, stage):
    confusion, moves, sources = [], [], []
    for case in CALIBRATION_CASES:
        counts = torch.zeros((classes, classes), dtype=torch.long, device="cuda")
        shifted = torch.zeros((classes, classes, classes), dtype=torch.long, device="cuda")
        frame_count = torch.zeros_like(counts)
        for number, row in enumerate(rows):
            if number % 16 == 0:
                state(stage, "calibrating_semantic_transitions", dataset=domain, condition=case,
                      image=number, total=len(rows))
            raw = protocol_input(row, case)
            with precision():
                corrected, original, proposed = ranking_views(ranker, raw, domain)
                if number == 0:
                    anchor, deployed = ranker(raw, domain)
                    if not torch.equal(anchor, corrected) or not torch.equal(deployed, proposed):
                        raise RuntimeError("The proposal path differed from its packaged ranking.")
            target = row["label"].cuda().flatten()
            valid = target != 255
            truth = target[valid]
            old, new = original.argmax(dim=1).flatten()[valid], proposed.argmax(dim=1).flatten()[valid]
            counts += torch.bincount(truth * classes + old, minlength=classes**2).reshape_as(counts)
            change = old != new
            key = (old[change] * classes + new[change]) * classes + truth[change]
            delta = torch.bincount(key, minlength=classes**3).reshape_as(shifted)
            shifted += delta
            frame_count += delta.sum(dim=-1) > 0
        confusion.append(counts.cpu().numpy())
        moves.append(shifted.cpu().numpy())
        sources.append(frame_count.cpu().numpy())
    return tuple(np.stack(items) for items in (confusion, moves, sources))


@torch.inference_mode()
def validate(ranker, domain, group, table, stage):
    classes, rows = group
    scores = {i: {} for i in range(len(ARMS))}
    for case in CONDITIONS:
        state(stage, "validating_semantic_transitions", dataset=domain, condition=case)
        meters = [ImageScore(classes) for _ in ARMS]
        for row in rows:
            raw = protocol_input(row, case)
            with precision():
                _, original, proposed = ranking_views(ranker, raw, domain)
            guarded = retain_supported(original, proposed, table)
            for prediction, meter in zip((original, proposed, guarded), meters, strict=True):
                add_segmentation(meter, prediction, row["label"])
        for i, meter in enumerate(meters):
            scores[i][case] = meter.result()["miou"]
    return scores


def calibration_rows(domain, source, count, seed, used, excluded):
    manifest, training = rows_for(domain, "train")
    if source == "train":
        available = [row for row in training if row["id"] not in used]
    elif source == "val":
        _, validation = rows_for(domain, "val")
        train_frame_keys = {row["id"].split(":", 1)[1] for row in training}
        available = [row for row in validation if row["id"] not in excluded
                     and row["id"].split(":", 1)[1] not in train_frame_keys]
    else:
        raise ValueError("Only training and development validation can calibrate transitions.")
    return manifest, training_sources(available, count, seed, domain, excluded)


@torch.inference_mode()
def fit(run, calibration_source="train"):
    cfg = load(run / "config.json")
    stage = run / ("train_control" if cfg.get("calibration_contrast") and calibration_source == "train" else "fit")
    state(stage, "loading_semantic_transition_fit")
    base, _, _ = verified_checkpoint(run.parent / cfg["parent"])
    rank_root = run.parent / cfg["ranked"]
    rank_summary, path, bundle = verified_checkpoint(rank_root)
    records = load(rank_root / "calibration.json")
    reference = load(run.parent / cfg["matched_protocol"] / "summary.json")
    if (reference["checkpoint_sha256"] != base["checkpoint_sha256"]
            or bundle["provenance"]["parent_checkpoint_sha256"] != base["checkpoint_sha256"]
            or bundle["provenance"]["semantic_rank_evidence_sha256"] != digest(rank_root / "calibration.json")
            or "semantic_rank" not in bundle):
        raise ValueError("The transition calibration requires the verified nonzero ranker.")
    split_path = run.parent / cfg["selection_splits"]
    split = load(split_path)
    validation = validation_panels(split_path)
    torch.backends.cuda.matmul.allow_tf32 = True
    ranker = load_unified(path, rank_summary["checkpoint_sha256"], "cuda")
    tables, evidence = {}, {}
    metrics = {i: {} for i in range(len(ARMS))}
    for domain in DATASETS:
        excluded = set(split[domain]["validation"])
        excluded.update(x for panel in reference["thermal"][domain].values() for x in panel["source_ids"])
        used = set(records["training"][domain]["training_sources"])
        manifest, rows = calibration_rows(domain, calibration_source, cfg["images_per_domain"], cfg["seed"], used, excluded)
        confusion, moves, support = collect(ranker, domain, manifest.classes, rows, stage)
        table, accepted, estimate = choose_transitions(confusion, moves, support, cfg["min_sources_per_condition"])
        tables[domain] = table
        evidence[domain] = {"calibration_ids": [row["id"] for row in rows], "confusion": confusion.tolist(),
                            "proposals": moves.tolist(), "frame_support": support.tolist(), "acceptance_order": accepted,
                            "estimated_miou": estimate}
        outcomes = validate(ranker, domain, validation[domain], table.cuda(), stage)
        for i, result in outcomes.items():
            metrics[i][domain] = result
    picked, ranked = select(metrics, cfg["selection_tolerance"])
    report = stage / "calibration.json"
    save(report, {"preferred_arm": ARMS[picked], "arms": ARMS, "ranked": ranked, "miou": metrics,
                  "calibration_source": calibration_source,
                  "training_evidence": evidence, "selection_sha256": digest(split_path)})
    package = {**bundle, "semantic_transition": tables, "provenance": {**bundle["provenance"],
               "semantic_transition_parent_sha256": rank_summary["checkpoint_sha256"],
               "semantic_transition_source_sha256": digest(SOURCE),
               "semantic_transition_config_sha256": digest(run / "config.json"),
               "semantic_transition_calibration_sha256": digest(report)}}
    output = stage / "weights/unified.pt"
    save_checkpoint(package, output)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "score": ranked[2]["score"],
                                  "preferred_arm": ARMS[picked], "checkpoint_sha256": digest(output)})
    state(stage, "complete", preferred_arm=ARMS[picked])


def verify_gate(stage, run, cfg, rank, ranked, base, expected_source=None):
    selected, selected_path, guarded = verified_checkpoint(stage)
    table = guarded.pop("semantic_transition")
    verify_pair(ranked, guarded)
    if not equal_state(base["candidate"], guarded["candidate"]):
        raise ValueError("The veto study changed frozen model parameters.")
    provenance = guarded["provenance"]
    report = stage / "calibration.json"
    if (provenance["semantic_transition_parent_sha256"] != rank["checkpoint_sha256"]
            or provenance["semantic_transition_source_sha256"] != digest(SOURCE)
            or provenance["semantic_transition_config_sha256"] != digest(run / "config.json")
            or provenance["semantic_transition_calibration_sha256"] != digest(report)):
        raise ValueError("The semantic transition fit evidence changed.")
    recipe = load(report)
    if expected_source is not None and recipe["calibration_source"] != expected_source:
        raise ValueError("The two veto packages must use their declared calibration sources.")
    for domain, row in recipe["training_evidence"].items():
        fitted, _, _ = choose_transitions(*(np.asarray(row[k]) for k in ("confusion", "proposals", "frame_support")),
                                          cfg["min_sources_per_condition"])
        if not torch.equal(fitted, table[domain]):
            raise ValueError(f"The fitted transitions changed for {domain}.")
    return selected, selected_path, recipe


@torch.inference_mode()
def review(run):
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    source, base_path, base = verified_checkpoint(parent)
    rank, rank_path, ranked = verified_checkpoint(run.parent / cfg["ranked"])
    verify_pair(base, {key: value for key, value in ranked.items() if key != "semantic_rank"})
    contrast = cfg.get("calibration_contrast", False)
    selected, selected_path, holdout = verify_gate(run / "fit", run, cfg, rank, ranked, base, "val" if contrast else None)
    torch.backends.cuda.matmul.allow_tf32 = True
    arms, reports, paths = ARMS, (source, rank, selected), (base_path, rank_path, selected_path)
    if contrast:
        train, control_path, control = verify_gate(run / "train_control", run, cfg, rank, ranked, base, "train")
        for domain in DATASETS:
            left, right = (table["training_evidence"][domain]["calibration_ids"] for table in (control, holdout))
            if len(left) != len(right) or set(left) & set(right):
                raise ValueError(f"The calibration sample size or disjointness changed for {domain}.")
        if any(holdout["miou"][str(i)] != control["miou"][str(i)] for i in (0, 1)):
            raise ValueError("The frozen and original ranking validation controls changed.")
        arms = (*arms[:2], "train_gate", "heldout_gate")
        reports = (*reports[:2], train, selected)
        paths = (*paths[:2], control_path, selected_path)
        metrics = {0: control["miou"]["0"], 1: control["miou"]["1"],
                   2: control["miou"]["2"], 3: holdout["miou"]["2"]}
        pick, choices = select(metrics, cfg["selection_tolerance"])
        save(run / "selection.json", {"arms": arms, "preferred_arm": arms[pick], "ranked": choices})
    reports = dict(zip(arms, reports, strict=True))
    pipes = {name: load_unified(path, reports[name]["checkpoint_sha256"], "cuda")
             for name, path in zip(arms, paths, strict=True)}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, source, parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "fit_val", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.mode == "review":
        review(run)
    else:
        fit(run, "val" if args.mode == "fit_val" else "train")
