"""Replay the same fitted disagreement readout with domain-specific fallback."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .column_correction import digest
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_disagreement_study import DEPENDENCIES
from .semantic_guarded_interpolation import select
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, state


DOMAIN_SOURCE = "semantic_domain_disagreement.py"


def amounts_by_domain(validation, tolerance):
    amounts, audit = {}, {}
    for name in DATASETS:
        observations = {float(amount): {name: row[name]} for amount, row in validation.items()}
        amounts[name], audit[name] = select(observations, tolerance)
    return amounts, audit


def matched_inputs(run, cfg):
    previous = run.parent / cfg["uniform_fit"]
    parent = run.parent / cfg["parent"]
    control, _, package = verified_checkpoint(previous)
    base, base_path, bundle = verified_checkpoint(parent)
    evidence = load(previous / "calibration.json")
    table_file = previous / "weights/gate_tables.pt"
    tables = torch.load(table_file, map_location="cpu", weights_only=True)
    config = load(previous.parent / "config.json")
    split = run.parent / cfg["selection_splits"]
    provenance = package["provenance"]
    if (provenance["semantic_disagreement_parent_sha256"] != base["checkpoint_sha256"]
            or provenance["semantic_disagreement_tables_sha256"] != digest(table_file)
            or provenance["semantic_disagreement_evidence_sha256"] != digest(previous / "calibration.json")
            or provenance["semantic_disagreement_config_sha256"] != digest(previous.parent / "config.json")
            or evidence["selection_sha256"] != digest(split)
            or any(cfg[key] != config[key] for key in ("selection_splits", "matched_protocol", "thermal_panels", "selection_tolerance"))
            or set(map(float, evidence["miou"])) != set(config["strengths"])):
        raise ValueError("The domain fallback must replay the original fitted gates and validation protocol.")
    shared = {key: data for key, data in bundle.items() if key != "provenance"}
    if not equal_state(shared, {key: data for key, data in package.items()
                               if key not in ("provenance", "semantic_disagreement")}):
        raise ValueError("The original calibration changed a frozen model tensor.")
    return previous, control, evidence, tables, base, base_path, bundle


def pack(run):
    stage = run / "pack"
    state(stage, "selecting_domain_fallback")
    cfg = load(run / "config.json")
    previous, control, evidence, tables, base, _, bundle = matched_inputs(run, cfg)
    amounts, audit = amounts_by_domain(evidence["miou"], cfg["selection_tolerance"])
    selected = stage / "selection.json"
    save(selected, {"amount_by_domain": amounts, "audit": audit, "uniform_amount": control["amount"],
                    "uniform_sha256": control["checkpoint_sha256"], "selection_sha256": evidence["selection_sha256"]})
    source = {name: digest(Path(__file__).with_name(name)) for name in (*DEPENDENCIES, DOMAIN_SOURCE)}
    result = {**bundle, "provenance": {**bundle["provenance"], "semantic_disagreement_sources": source,
              "semantic_disagreement_parent_sha256": base["checkpoint_sha256"],
              "semantic_domain_uniform_sha256": control["checkpoint_sha256"],
              "semantic_domain_uniform_evidence_sha256": digest(previous / "calibration.json"),
              "semantic_domain_config_sha256": digest(run / "config.json"),
              "semantic_domain_selection_sha256": digest(selected)}}
    if any(amounts.values()):
        result["semantic_disagreement"] = {"amount": amounts, "tables": tables,
                                            "reference_sha256": evidence["reference_sha256"]}
    path = stage / "weights/unified.pt"
    save_checkpoint(result, path)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "amount_by_domain": amounts,
                                  "score": mean(audit[name][amount]["score"] for name, amount in amounts.items()),
                                  "checkpoint_sha256": digest(path)})
    state(stage, "complete", amount_by_domain=amounts)


@torch.inference_mode()
def review(run):
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load(run / "config.json")
    previous, control, evidence, tables, base, base_path, original = matched_inputs(run, cfg)
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    anchor, anchor_path, _ = verified_checkpoint(anchor_dir)
    chosen, path, bundle = verified_checkpoint(run / "pack")
    route = bundle.pop("semantic_disagreement", None)
    provenance = bundle["provenance"]
    choice, _ = amounts_by_domain(evidence["miou"], cfg["selection_tolerance"])
    if (choice != chosen["amount_by_domain"] or
            provenance["semantic_disagreement_parent_sha256"] != base["checkpoint_sha256"]
            or provenance["semantic_domain_uniform_sha256"] != control["checkpoint_sha256"]
            or provenance["semantic_domain_uniform_evidence_sha256"] != digest(previous / "calibration.json")
            or provenance["semantic_domain_config_sha256"] != digest(run / "config.json")
            or provenance["semantic_domain_selection_sha256"] != digest(run / "pack/selection.json")):
        raise ValueError("The domain fallback did not use the recorded selection.")
    if not equal_state({k: v for k, v in original.items() if k != "provenance"},
                       {k: v for k, v in bundle.items() if k != "provenance"}):
        raise ValueError("Domain fallback changed existing model tensors.")
    if (any(choice.values()) and (route is None or route["amount"] != choice or not equal_state(route["tables"], tables)
                                  or route["reference_sha256"] != evidence["reference_sha256"])):
        raise ValueError("The packed routing must retain the original fit and weights.")
    if not any(choice.values()) and route is not None:
        raise ValueError("The selected exact fallback must preserve the frozen model.")
    reports = {"frozen": anchor, "original_ranked": base, "domain_gate": chosen}
    pipes = {"frozen": load_unified(anchor_path, anchor["checkpoint_sha256"], "cuda"),
             "original_ranked": load_unified(base_path, base["checkpoint_sha256"], "cuda"),
             "domain_gate": load_unified(path, chosen["checkpoint_sha256"], "cuda")}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"pack": pack, "review": review}[args.mode](args.run.resolve())
