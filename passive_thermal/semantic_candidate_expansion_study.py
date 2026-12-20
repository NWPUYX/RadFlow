"""Fit and audit shared third proposals against a frozen two-proposal RadFlow."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .column_correction import digest
from .comparison_runtime import precision
from .development_protocol_study import ImageScore, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_candidate_expansion import FEATURES, expansion_inputs, select_expanded
from .semantic_candidate_outcomes import fit_outcomes, outcome_sample, select_outcomes
from .semantic_disagreement_study import fit_gate
from .semantic_domain_disagreement_study import amounts_by_domain
from .semantic_guarded_interpolation import CONDITIONS
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .semantic_transition_study import calibration_rows
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, add_segmentation, state


SOURCE = Path(__file__).with_name("semantic_candidate_expansion.py")
OUTCOME_SOURCE = Path(__file__).with_name("semantic_candidate_outcomes.py")


@torch.no_grad()
def sample(pipe, domain, row, case, phase, cap):
    raw = protocol_input(row, case)
    with precision():
        _, _, incumbent, candidates, shared, features = expansion_inputs(pipe, raw, domain)
    target = row["label"].to(incumbent.device)[None, None].expand_as(candidates)
    reference = incumbent[:, None].expand_as(candidates)
    target, reference, candidates = target.reshape(-1), reference.reshape(-1), candidates.reshape(-1)
    correct = candidates == target
    usable = shared.flatten() & (target != 255) & (correct | (reference == target))
    group = 2 * target + correct.long()
    selection = []
    for key in group[usable].unique():
        positions = torch.where(usable & (group == key))[0]
        taken = min(len(positions), cap)
        steps = torch.arange(taken, device=positions.device) * len(positions) // taken
        selection.append(positions[(steps + phase) % len(positions)])
    at = torch.cat(selection) if selection else candidates[:0]
    return reference[at], candidates[at], features.reshape(-1, FEATURES)[at], correct[at], target[at]


@torch.inference_mode()
def validate(pipe, name, group, table, strengths, stage, select_candidates=select_expanded):
    classes, rows = group
    results = {amount: {} for amount in strengths}
    params = {key: tensor.cuda() for key, tensor in table.items()}
    for case in CONDITIONS:
        state(stage, "validating_candidate_expansion", dataset=name, condition=case)
        meters = {amount: ImageScore(classes) for amount in strengths}
        for index, row in enumerate(rows):
            raw = protocol_input(row, case)
            with precision():
                restored, primary, *candidates = expansion_inputs(pipe, raw, name)
                if index == 0:
                    fixed, deployed = pipe(raw, name)
                    if not torch.equal(fixed, restored) or not torch.equal(deployed, primary):
                        raise RuntimeError(f"Candidate expansion did not reproduce RF115 for {name}/{case}.")
            for amount, metric in meters.items():
                add_segmentation(metric, select_candidates(primary, *candidates, params, amount), row["label"])
        for amount, meter in meters.items():
            results[amount][case] = meter.result()["miou"]
    return results


def fit(run):
    stage = run / "fit"
    state(stage, "loading_candidate_expansion")
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    reference, path, original = verified_checkpoint(parent)
    diagnostic_path = run.parent / cfg["diagnostic"]
    diagnostic = load(diagnostic_path)
    physical = load(run.parent / cfg["matched_protocol"] / "summary.json")
    if (diagnostic["checkpoint_sha256"] != reference["checkpoint_sha256"]
            or original["provenance"]["parent_checkpoint_sha256"] != physical["checkpoint_sha256"]):
        raise ValueError("Candidate expansion requires the RF115 evaluated by the depth diagnostic.")
    split_path = run.parent / cfg["selection_splits"]
    split_data = load(split_path)
    selection = validation_panels(split_path)
    old = load(parent / "calibration.json")
    binary = None
    outcome = cfg.get("outcome_calibration", False)
    if type(outcome) is not bool:
        raise ValueError("Use a boolean outcome calibration flag.")
    if outcome:
        binary = run.parent / cfg["binary_fit"]
        _, _, binary_package = verified_checkpoint(binary)
        binary_cfg = load(binary.parent / "config.json")
        binary_proof = binary_package["provenance"]
        binary_weights = binary / "weights/expansion_tables.pt"
        if (any(cfg[key] != binary_cfg[key] for key in ("parent", "diagnostic", "selection_splits", "strengths",
                                                         "selection_tolerance", "images_per_domain", "seed", "sample_cap"))
                or binary_proof["semantic_expansion_parent_sha256"] != reference["checkpoint_sha256"]
                or binary_proof["semantic_expansion_tables_sha256"] != digest(binary_weights)):
            raise ValueError("The three-outcome calibration requires the original eligible candidate pairs.")
        fixed_support = torch.load(binary_weights, weights_only=True)
    strengths = cfg["strengths"]
    if 0. not in strengths or any(not 0. <= value <= 1. for value in strengths):
        raise ValueError("Candidate expansion requires the exact zero-amount fallback.")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = load_unified(path, reference["checkpoint_sha256"], "cuda")
    metrics = {value: {} for value in strengths}
    tables, records = {}, {}
    for name in DATASETS:
        excluded = set(split_data[name]["validation"])
        excluded.update(source for panel in physical["thermal"][name].values() for source in panel["source_ids"])
        manifest, sources = calibration_rows(name, "val", cfg["images_per_domain"], cfg["seed"], set(), excluded)
        ids = [row["id"] for row in sources]
        if ids != old["fitting_sources"][name]["source_ids"]:
            raise ValueError(f"Calibration sources changed for the extended candidate readout in {name}.")
        samples = []
        supported = fixed_support[name]["supported"].cuda() if outcome else None
        for i, row in enumerate(sources):
            if i % 16 == 0:
                state(stage, "extracting_shared_nonwinner_candidates", dataset=name, current=i, total=len(sources))
            for case in ("observed", "0.06"):
                args = (pipe, name, row, case, i, cfg["sample_cap"])
                samples.append(outcome_sample(*args, supported) if outcome else sample(*args))
        tables[name], records[name] = (fit_outcomes(samples, supported) if outcome
                                       else fit_gate(samples, manifest.classes))
        records[name]["source_ids"] = ids
        inference_rule = select_outcomes if outcome else select_expanded
        for value, scores in validate(pipe, name, selection[name], tables[name], strengths, stage, inference_rule).items():
            metrics[value][name] = scores
    amounts, audit = amounts_by_domain(metrics, cfg["selection_tolerance"])
    calibration = stage / "calibration.json"
    save(calibration, {"training": records, "miou": metrics, "amount_by_domain": amounts, "audit": audit,
                       "selection_sha256": digest(split_path)})
    table_file = stage / "weights/expansion_tables.pt"
    save_checkpoint(tables, table_file)
    result = {**original, "provenance": {**original["provenance"], "semantic_expansion_source_sha256": digest(SOURCE),
              "semantic_expansion_parent_sha256": reference["checkpoint_sha256"],
              "semantic_expansion_diagnostic_sha256": digest(diagnostic_path),
              "semantic_expansion_config_sha256": digest(run / "config.json"),
              "semantic_expansion_calibration_sha256": digest(calibration),
              "semantic_expansion_tables_sha256": digest(table_file)}}
    if binary is not None:
        result["provenance"]["semantic_expansion_outcome_source_sha256"] = digest(OUTCOME_SOURCE)
        result["provenance"]["semantic_expansion_binary_tables_sha256"] = digest(binary_weights)
    if any(amounts.values()):
        result["semantic_expansion"] = {"amount_by_domain": amounts, "tables": tables}
        if outcome:
            result["semantic_expansion"]["outcome_calibration"] = True
    output = stage / "weights/unified.pt"
    save_checkpoint(result, output)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "amount_by_domain": amounts,
                                  "score": mean(audit[name][value]["score"] for name, value in amounts.items()),
                                  "checkpoint_sha256": digest(output)})
    state(stage, "complete", amount_by_domain=amounts)


@torch.inference_mode()
def review(run):
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    baseline, model, original = verified_checkpoint(parent)
    anchor, anchor_model, _ = verified_checkpoint(anchor_dir)
    candidate, path, bundle = verified_checkpoint(run / "fit")
    expansion = bundle.pop("semantic_expansion", None)
    provenance = bundle["provenance"]
    if (not equal_state({k: x for k, x in original.items() if k != "provenance"},
                        {k: x for k, x in bundle.items() if k != "provenance"})
            or provenance["semantic_expansion_parent_sha256"] != baseline["checkpoint_sha256"]):
        raise ValueError("The expanded candidates changed the parent model.")
    artifacts = {"source": SOURCE, "config": run / "config.json", "diagnostic": run.parent / cfg["diagnostic"],
                 "calibration": run / "fit/calibration.json", "tables": run / "fit/weights/expansion_tables.pt"}
    for key, artifact in artifacts.items():
        if provenance[f"semantic_expansion_{key}_sha256"] != digest(artifact):
            raise ValueError(f"The expansion evidence {key} changed.")
    outcome = cfg.get("outcome_calibration", False)
    if outcome:
        prior_table = run.parent / cfg["binary_fit"] / "weights/expansion_tables.pt"
        if (provenance["semantic_expansion_outcome_source_sha256"] != digest(OUTCOME_SOURCE)
                or provenance["semantic_expansion_binary_tables_sha256"] != digest(prior_table)):
            raise ValueError("The reviewed outcome calibration changed its fitting implementation or supported pairs.")
        prior = torch.load(prior_table, weights_only=True)
        fitted = torch.load(artifacts["tables"], weights_only=True)
        if not all(torch.equal(fitted[name]["supported"], prior[name]["supported"]) for name in fitted):
            raise ValueError("The set of eligible class pairs changed during outcome calibration.")
    amount = candidate["amount_by_domain"]
    if any(amount.values()) != (expansion is not None):
        raise ValueError("The expansion fallback differs from the validation result.")
    if expansion is not None and (expansion["amount_by_domain"] != amount
            or expansion.get("outcome_calibration", False) != outcome or not equal_state(
            expansion["tables"], torch.load(artifacts["tables"], weights_only=True))):
        raise ValueError("The expanded readout differs from the selected calibration.")
    reports = {"frozen": anchor, "paired_gate": baseline, "expanded": candidate}
    paths = {"frozen": anchor_model, "paired_gate": model, "expanded": path}
    pipes = {name: load_unified(weight, reports[name]["checkpoint_sha256"], "cuda") for name, weight in paths.items()}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
