"""Measure the effect of expanding independent source support for proposal calibration."""

import argparse
from pathlib import Path

import torch

from .column_correction import digest
from .comparison_runtime import precision
from .comparison_segmentation import split_manifest
from .development_protocol_study import ImageScore, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_candidate_private_study import fit_private, stratified_proposals
from .semantic_candidate_risk import select_risk_bounded
from .semantic_external_proposals import proposal_fields
from .semantic_guarded_interpolation import CONDITIONS, select
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .semantic_normalization_study import training_sources
from .study import load, save
from .unified_inference import load_unified
from .unified_study import add_segmentation, state


SOURCE = Path(__file__)


def inputs(run, cfg):
    control = run.parent / cfg["control"]
    prior, path, package = verified_checkpoint(control / "fit")
    parent_result = load(control / "summary.json")
    parent_cfg = load(control / "config.json")
    external = run.parent / parent_cfg["external_control"]
    ext_cfg = load(external / "config.json")
    ext_records = load(external / "fit/calibration.json")
    same = ("matched_protocol", "thermal_panels", "selection_splits", "selection_tolerance", "seed", "sample_cap")
    route = package["semantic_competing_proposals"]
    if (not parent_result["matched_correction_exact"]
            or prior["checkpoint_sha256"] != parent_result["arms"]["competing"]["checkpoint_sha256"]
            or any(cfg[key] != parent_cfg[key] for key in same)
            or any(cfg[key] != ext_cfg[key] for key in ("minimum_sources", "minimum_pixels"))
            or set(cfg["domains"]) != {name for name, strength in route["levels"].items() if not strength}
            or any(not package["semantic_external_proposals"]["levels"][name] for name in cfg["domains"])):
        raise ValueError("Source expansion requires the unchanged RF133 decision rule and its inactive competition domains.")
    return prior, path, package, ext_records


def candidates(name, plan, matched, seed, original_ids):
    manifest = split_manifest(name, "val")
    train = manifest.dataset("train", "seg").rows
    if name == "fmb":
        unique = {}
        for row in train:
            unique.setdefault(row["source_id"], row)
        train = unique.values()
    else:
        train = [row for row in train if row.get("condition") == "observed"]
    train_keys = {row["id"].split(":", 1)[1] for row in train}
    blocked = set(plan[name]["validation"])
    blocked.update(source for panel in matched["thermal"][name].values() for source in panel["source_ids"])
    validation = manifest.dataset("val", "seg")
    eligible = {row["id"]: (index, row) for index, row in enumerate(validation.rows)
                if row.get("condition") == "observed" and row["id"] not in blocked
                and row["id"].split(":", 1)[1] not in train_keys}
    ordered = training_sources([row for _, row in eligible.values()], len(eligible), seed, name, blocked)
    source_ids = [row["id"] for row in ordered]
    if len(source_ids) <= len(original_ids) or source_ids[:len(original_ids)] != original_ids:
        raise ValueError(f"Expanded sources for {name} must add observations after the entire original prefix.")
    return manifest.classes, validation, [eligible[source][0] for source in source_ids], source_ids


def fields(pipe, name, row, case):
    raw = protocol_input(row, case)
    with precision():
        corrected, primary = pipe.base(raw, name)
        proposal = proposal_fields(primary, pipe.references[name](corrected))
    if case == "observed" and not torch.equal(corrected, raw):
        raise ValueError(f"Observed correction did not exactly fall back for {name}/{row['id']}.")
    return corrected, primary, proposal


@torch.no_grad()
def measure(control, name, group, candidate):
    pipe = control.control
    classes, rows = group
    level, limit = pipe.levels[name], pipe.base.limits[name]
    meters = {arm: {} for arm in ("control", "expanded")}
    for case in CONDITIONS:
        baseline, variant = ImageScore(classes), ImageScore(classes)
        for index, row in enumerate(rows):
            corrected, primary, proposal = fields(pipe, name, row, case)
            reference = select_risk_bounded(primary, *proposal, pipe.tables[name], level, limit)
            if index == 0:
                with precision():
                    image, scores = control(protocol_input(row, case), name)
                if not torch.equal(corrected, image) or not torch.equal(reference, scores):
                    raise ValueError(f"Expanded calibration changed the original inference at {name}/{case}.")
            add_segmentation(baseline, reference, row["label"])
            add_segmentation(variant, select_risk_bounded(primary, *proposal, candidate, level, limit), row["label"])
        meters["control"][case] = baseline.result()["miou"]
        meters["expanded"][case] = variant.result()["miou"]
    return meters


def pick(name, observations, tolerance):
    chosen, audit = select({0.: {name: observations["control"]}, 1.: {name: observations["expanded"]}}, tolerance)
    return "expanded" if chosen else "control", audit


def fit(run):
    stage = run / "fit"
    state(stage, "loading_calibration_support_study")
    cfg = load(run / "config.json")
    prior, path, package, old = inputs(run, cfg)
    split_path = run.parent / cfg["selection_splits"]
    plan, selected_sets = load(split_path), validation_panels(split_path)
    reference = load(run.parent / cfg["matched_protocol"] / "summary.json")
    route = package["semantic_external_proposals"]
    torch.backends.cuda.matmul.allow_tf32 = True
    control = load_unified(path, prior["checkpoint_sha256"], "cuda")
    evidence, reconstructed = {}, {}
    for name in cfg["domains"]:
        record = old["training"]["unip_s"][name]
        classes, dataset, indices, ids = candidates(name, plan, reference, cfg["seed"], record["source_ids"])
        groups = []
        for phase, index in enumerate(indices):
            if phase % 8 == 0:
                state(stage, "extracting_expanded_calibration_sources", dataset=name, current=phase, total=len(indices))
            row = dataset[index]
            with torch.no_grad():
                groups.append([stratified_proposals(*fields(control.control, name, row, case)[2], row["label"], phase,
                                                     cfg["sample_cap"], classes) for case in ("observed", "0.06")])
        original = route["tables"][name]
        limits = (cfg["minimum_sources"], cfg["minimum_pixels"])
        prefix, check = fit_private(groups[:len(record["source_ids"])], original["utility"], *limits)
        # CUDA reductions can change the final LBFGS digits. Integer evidence must match exactly.
        errors = {key: float((prefix[key] - original[key]).abs().max()) for key in ("weight", "bias")}
        check["outcome_order"] = list(check["outcome_order"])
        if (max(errors.values()) > 3.e-4 or not torch.equal(prefix["supported"], original["supported"])
                or not torch.equal(prefix["utility"], original["utility"])
                or any(check[key] != record[key] for key in check)):
            raise ValueError(f"Original 48-source calibration did not reproduce for {name}.")
        fresh, audit = fit_private(groups, original["utility"], *limits)
        reconstructed[name] = fresh
        state(stage, "validating_expanded_calibration_support", dataset=name)
        result = measure(control, name, selected_sets[name], {key: value.cuda() for key, value in fresh.items()})
        if result["control"] != old["miou"]["unip_s"][str(route["levels"][name])][name]:
            raise ValueError(f"Original four-condition validation scores changed for {name}.")
        selected, selection = pick(name, result, cfg["selection_tolerance"])
        evidence[name] = {"source_ids": ids, "old_fitted_pairs": record["fitted_pairs"], "prefix_max_abs_error": errors,
                          "training": audit,
                          "miou": result, "selected": selected, "validation": selection}
        if selected == "expanded":
            route["tables"][name] = fresh
    candidates_path = stage / "weights/expanded_tables.pt"
    save_checkpoint(reconstructed, candidates_path)
    proof = stage / "calibration.json"
    save(proof, {"domains": evidence, "selection_sha256": digest(split_path), "tables_sha256": digest(candidates_path)})
    package["provenance"].update(calibration_support_parent_sha256=prior["checkpoint_sha256"],
                                 calibration_support_source_sha256=digest(SOURCE),
                                 calibration_support_config_sha256=digest(run / "config.json"),
                                 calibration_support_evidence_sha256=digest(proof))
    checkpoint = stage / "weights/unified.pt"
    save_checkpoint(package, checkpoint)
    selected = {name: evidence[name]["selected"] for name in cfg["domains"]}
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "selected": selected,
                                  "checkpoint_sha256": digest(checkpoint)})
    state(stage, "complete", selected=selected)


def review(run):
    cfg = load(run / "config.json")
    prior, path, original, old = inputs(run, cfg)
    report, new_path, bundle = verified_checkpoint(run / "fit")
    split_path = run.parent / cfg["selection_splits"]
    proof, candidates_path = run / "fit/calibration.json", run / "fit/weights/expanded_tables.pt"
    study = load(proof)
    reference = load(run.parent / cfg["matched_protocol"] / "summary.json")
    split = load(split_path)
    hashes = {"parent": prior["checkpoint_sha256"], "source": digest(SOURCE), "config": digest(run / "config.json"),
              "evidence": digest(proof)}
    if (study["selection_sha256"] != digest(split_path) or study["tables_sha256"] != digest(candidates_path)
            or any(bundle["provenance"][f"calibration_support_{key}_sha256"] != value for key, value in hashes.items())):
        raise ValueError("The expanded calibration artifacts changed after fitting.")
    tables = torch.load(candidates_path, weights_only=True, map_location="cpu")
    for name in cfg["domains"]:
        row = study["domains"][name]
        _, _, _, ids = candidates(name, split, reference, cfg["seed"], old["training"]["unip_s"][name]["source_ids"])
        target, _ = pick(name, row["miou"], cfg["selection_tolerance"])
        if ids != row["source_ids"] or target != row["selected"] or target != report["selected"][name]:
            raise ValueError(f"Expanded calibration selection changed for {name}.")
        if target == "expanded":
            original["semantic_external_proposals"]["tables"][name] = tables[name]
    if not equal_state({k: v for k, v in bundle.items() if k != "provenance"},
                       {k: v for k, v in original.items() if k != "provenance"}):
        raise ValueError("The candidate checkpoint changed state outside the selected calibration tables.")
    torch.backends.cuda.matmul.allow_tf32 = True
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    anchor, anchor_path, _ = verified_checkpoint(anchor_dir)
    reports = {"frozen": anchor, "rf133": prior, "expanded": report}
    paths = {"frozen": anchor_path, "rf133": path, "expanded": new_path}
    pipes = {key: load_unified(paths[key], value["checkpoint_sha256"], "cuda") for key, value in reports.items()}
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
