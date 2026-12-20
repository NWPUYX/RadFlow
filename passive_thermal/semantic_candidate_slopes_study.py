"""Fit class-pair margin slopes while holding the RF120 decision fixed."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .column_correction import digest
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_candidate_expansion_study import validate
from .semantic_candidate_outcomes import outcome_sample
from .semantic_candidate_slopes import fit_slopes, select_slopes
from .semantic_domain_disagreement_study import amounts_by_domain
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .semantic_transition_study import calibration_rows
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, state


SOURCE = Path(__file__).with_name("semantic_candidate_slopes.py")
LEVELS = (0., .25, .5, .75, 1.)


def inputs(run, cfg):
    folder = run.parent / cfg["risk_fit"]
    control, path, package = verified_checkpoint(folder)
    comparison = load(folder.parent / "config.json")
    reference = load(folder / "calibration.json")
    utility_folder = run.parent / comparison["utility_fit"]
    utility_cfg = load(utility_folder.parent / "config.json")
    records = load(utility_folder / "calibration.json")["training"]
    original_counts = load(run.parent / utility_cfg["outcome_fit"] / "calibration.json")["training"]
    same = ("matched_protocol", "thermal_panels", "selection_splits", "selection_tolerance")
    if (any(cfg[k] != comparison[k] for k in same) or any(cfg[k] != utility_cfg[k] for k in
            ("images_per_domain", "sample_cap", "seed"))
            or reference["selection_sha256"] != digest(run.parent / cfg["selection_splits"])
            or reference["risk_limits"] != control["risk_limits"]
            or reference["risk_limits"] != package["semantic_expansion"]["risk_limits"]
            or package["provenance"]["semantic_expansion_risk_evidence_sha256"] != digest(folder / "calibration.json")):
        raise ValueError("The partial pooling comparison must start from the verified risk calibration.")
    return control, path, package, reference, records, original_counts


def fit(run):
    stage = run / "fit"
    state(stage, "loading_pair_slope_calibration")
    cfg = load(run / "config.json")
    prior, path, package, reference, records, counts = inputs(run, cfg)
    torch.backends.cuda.matmul.allow_tf32 = True
    control = load_unified(path, prior["checkpoint_sha256"], "cuda")
    split_path = run.parent / cfg["selection_splits"]
    split, validation = load(split_path), validation_panels(split_path)
    physical = load(run.parent / cfg["matched_protocol"] / "summary.json")
    route = package["semantic_expansion"]
    metrics, fits, details = {level: {} for level in LEVELS}, {}, {}
    for name in DATASETS:
        exclusions = set(split[name]["validation"])
        exclusions.update(source for panel in physical["thermal"][name].values() for source in panel["source_ids"])
        _, rows = calibration_rows(name, "val", cfg["images_per_domain"], cfg["seed"], set(), exclusions)
        ids = [row["id"] for row in rows]
        if ids != records[name]["source_ids"] or ids != counts[name]["source_ids"]:
            raise ValueError(f"The margin slope calibration changed the source list for {name}.")
        table = route["tables"][name]
        supported = table["supported"].cuda()
        samples = []
        for phase, row in enumerate(rows):
            if phase % 16 == 0:
                state(stage, "extracting_pair_slope_samples", dataset=name, current=phase, total=len(rows))
            samples.append([outcome_sample(control.base, name, row, case, phase, cfg["sample_cap"], supported)
                            for case in ("observed", "0.06")])
        population = torch.stack([view[-1] for source in samples for view in source]).sum(0).tolist()
        if population != counts[name]["population_counts"]:
            raise ValueError(f"Candidate eligibility changed for {name}.")
        fits[name], details[name] = fit_slopes(samples, table, cfg["minimum_sources"], cfg["ridge"])
        details[name].update(source_ids=ids, population_counts=population)
        effects = {key: tensor.cuda() for key, tensor in fits[name].items()}
        amount = route["amount_by_domain"][name]
        limit = route["risk_limits"][name]

        def rule(primary, incumbent, candidates, shared, features, table, level):
            return select_slopes(primary, incumbent, candidates, shared, features, table, amount, limit, effects, level)

        for level, scores in validate(control.base, name, validation[name], table, LEVELS, stage, rule).items():
            metrics[level][name] = scores
        control_key = next(key for key, value in reference["limit_grid"].items() if value == limit)
        if metrics[0.][name] != reference["miou"][control_key][name]:
            raise ValueError(f"Zero partial pooling does not reproduce the RF120 validation for {name}.")
    levels, audit = amounts_by_domain(metrics, cfg["selection_tolerance"])
    evidence = stage / "calibration.json"
    save(evidence, {"training": details, "miou": metrics, "levels": levels, "audit": audit,
                    "selection_sha256": digest(split_path)})
    if any(levels.values()):
        route["slope_calibration"] = {"levels": levels, "effects": fits}
    package["provenance"].update(semantic_expansion_slopes_source_sha256=digest(SOURCE),
                                 semantic_expansion_slopes_parent_sha256=prior["checkpoint_sha256"],
                                 semantic_expansion_slopes_evidence_sha256=digest(evidence),
                                 semantic_expansion_slopes_config_sha256=digest(run / "config.json"))
    output = stage / "weights/unified.pt"
    save_checkpoint(package, output)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "levels": levels,
                                  "score": mean(audit[name][level]["score"] for name, level in levels.items()),
                                  "checkpoint_sha256": digest(output)})
    state(stage, "complete", levels=levels)


@torch.inference_mode()
def review(run):
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load(run / "config.json")
    prior, original_path, original, _, records, original_counts = inputs(run, cfg)
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    anchor, base_path, _ = verified_checkpoint(anchor_dir)
    chosen, path, bundle = verified_checkpoint(run / "fit")
    effects = bundle["semantic_expansion"].pop("slope_calibration", None)
    provenance = bundle["provenance"]
    evidence = run / "fit/calibration.json"
    data = load(evidence)
    levels, _ = amounts_by_domain(data["miou"], cfg["selection_tolerance"])
    if (levels != chosen["levels"] or levels != data["levels"] or any(levels.values()) != (effects is not None)
            or (effects is not None and effects["levels"] != levels)
            or provenance["semantic_expansion_slopes_parent_sha256"] != prior["checkpoint_sha256"]
            or provenance["semantic_expansion_slopes_source_sha256"] != digest(SOURCE)
            or provenance["semantic_expansion_slopes_evidence_sha256"] != digest(evidence)
            or provenance["semantic_expansion_slopes_config_sha256"] != digest(run / "config.json")
            or data["selection_sha256"] != digest(run.parent / cfg["selection_splits"])
            or not equal_state({k: v for k, v in bundle.items() if k != "provenance"},
                               {k: v for k, v in original.items() if k != "provenance"})):
        raise ValueError("The margin slopes may only extend the verified RF120 package.")
    for name, proof in data["training"].items():
        if (proof["source_ids"] != records[name]["source_ids"]
                or proof["population_counts"] != original_counts[name]["population_counts"]
                or (effects is not None and effects["effects"][name]["slopes"][
                    torch.tensor(proof["source_counts"]) < cfg["minimum_sources"]].count_nonzero())):
            raise ValueError(f"Slope calibration source provenance disagrees for {name}.")
    reports = {"frozen": anchor, "risk_bounded": prior, "pair_slopes": chosen}
    paths = {"frozen": base_path, "risk_bounded": original_path, "pair_slopes": path}
    pipes = {key: load_unified(p, reports[key]["checkpoint_sha256"], "cuda") for key, p in paths.items()}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
