"""Evaluate reflected private runner-ups over the existing RF120 decision."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .column_correction import digest
from .comparison_runtime import precision
from .development_protocol_study import ImageScore, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_candidate_expansion import FEATURES
from .semantic_candidate_outcomes import OUTCOMES, fit_outcomes
from .semantic_candidate_private import private_inputs
from .semantic_candidate_risk import select_risk_bounded
from .semantic_candidate_slopes_study import inputs
from .semantic_domain_disagreement_study import amounts_by_domain
from .semantic_guarded_interpolation import CONDITIONS
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .semantic_transition_study import calibration_rows
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, add_segmentation, state


SOURCE = Path(__file__).with_name("semantic_candidate_private.py")
LEVELS = (0., .25, .5, .75, 1.)


@torch.no_grad()
def sample(control, name, row, condition, phase, cap, classes):
    raw = protocol_input(row, condition)
    with precision():
        _, _, incumbent, candidates, eligible, features = private_inputs(control, raw, name)
    return stratified_proposals(incumbent, candidates, eligible, features, row["label"], phase, cap, classes)


def stratified_proposals(incumbent, candidates, eligible, features, label, phase, cap, classes):
    target = label.to(incumbent.device)[None, None].expand_as(candidates)
    reference = incumbent[:, None].expand_as(candidates)
    eligible = (eligible & (target != 255)).flatten()
    target, reference, proposed = target.flatten(), reference.flatten(), candidates.flatten()
    outcome = torch.where(proposed == target, 0, torch.where(reference == target, 1, 2))
    code = (reference * classes + proposed) * OUTCOMES + outcome
    size = classes ** 2 * OUTCOMES
    populated = torch.where(eligible)[0]
    keys = code[populated]
    counts = keys.bincount(minlength=size).reshape(classes, classes, OUTCOMES)
    by_key = keys.argsort(stable=True)
    _, per_group = keys[by_key].unique_consecutive(return_counts=True)
    chosen, weights = [], []
    current = 0
    for number in per_group.tolist():
        chosen_count = min(number, cap)
        positions = torch.arange(chosen_count, device=code.device) * number // chosen_count
        chosen.append(by_key[(positions + phase) % number + current])
        weights.append(torch.full((chosen_count,), number / chosen_count, dtype=torch.float64, device=code.device))
        current += number
    selected = populated[torch.cat(chosen)] if chosen else populated
    masses = torch.cat(weights) if weights else features.new_empty(0, dtype=torch.float64)
    return (reference[selected], proposed[selected], features.reshape(-1, features.size(-1))[selected], outcome[selected],
            masses, counts)


def fit_private(groups, utility, minimum_sources, minimum_pixels):
    counts_by_source = torch.stack([sum(view[-1] for view in group) for group in groups])
    sources_by_outcome = (counts_by_source > 0).sum(0)
    population = counts_by_source.sum(0)
    supported = ((sources_by_outcome[..., :2] >= minimum_sources) & (population[..., :2] >= minimum_pixels)).all(-1)
    if supported.diag().any():
        raise ValueError("Private candidate calibration must exclude the incumbent label.")
    filtered = []
    for group in groups:
        for incumbent, proposed, features, outcome, mass, counts in group:
            chosen = supported[incumbent, proposed]
            filtered.append((incumbent[chosen], proposed[chosen], features[chosen], outcome[chosen], mass[chosen],
                             counts[supported].sum(0)))
    if supported.any():
        fitted, audit = fit_outcomes(filtered, supported)
    else:
        classes = len(supported)
        fitted = {"weight": torch.zeros(OUTCOMES, FEATURES), "bias": torch.zeros(classes, classes, OUTCOMES),
                  "supported": supported.cpu()}
        audit = {"population_counts": [0] * OUTCOMES, "sampled_counts": [0] * OUTCOMES}
    fitted["utility"] = utility.cpu()
    audit.update(eligible_counts=population.sum(dim=(0, 1)).tolist(), source_counts=sources_by_outcome.tolist(),
                 pair_counts=population.tolist(), fitted_pairs=int(supported.sum()))
    return fitted, audit


@torch.inference_mode()
def validate_private(control, name, group, stage, table):
    classes, rows = group
    results = {level: {} for level in LEVELS}
    limit = control.limits[name]
    for condition in CONDITIONS:
        state(stage, "validating_private_candidate_proposals", dataset=name, condition=condition)
        scores = {level: ImageScore(classes) for level in LEVELS}
        for index, row in enumerate(rows):
            raw = protocol_input(row, condition)
            with precision():
                restored, prior, *fields = private_inputs(control, raw, name)
                if index == 0:
                    old_image, old_logits = control(raw, name)
                    if not torch.equal(restored, old_image) or not torch.equal(prior, old_logits):
                        raise ValueError(f"The private candidate path must reproduce RF120 for {name}/{condition}.")
            for level, metric in scores.items():
                add_segmentation(metric, select_risk_bounded(prior, *fields, table, level, limit), row["label"])
        for level, metric in scores.items():
            results[level][condition] = metric.result()["miou"]
    return results


def fit(run):
    stage = run / "fit"
    state(stage, "loading_private_candidate_proposals")
    cfg = load(run / "config.json")
    previous, path, package, reference, sources, _ = inputs(run, cfg)
    torch.backends.cuda.matmul.allow_tf32 = True
    old = load_unified(path, previous["checkpoint_sha256"], "cuda")
    split_path = run.parent / cfg["selection_splits"]
    split, validation = load(split_path), validation_panels(split_path)
    matched = load(run.parent / cfg["matched_protocol"] / "summary.json")
    measurements, details, tables = {level: {} for level in LEVELS}, {}, {}
    for name in DATASETS:
        blocked = set(split[name]["validation"])
        blocked.update(source for panel in matched["thermal"][name].values() for source in panel["source_ids"])
        manifest, rows = calibration_rows(name, "val", cfg["images_per_domain"], cfg["seed"], set(), blocked)
        ids = [row["id"] for row in rows]
        if ids != sources[name]["source_ids"]:
            raise ValueError(f"The private proposal calibration changed the source list for {name}.")
        groups = []
        for phase, row in enumerate(rows):
            if phase % 16 == 0:
                state(stage, "extracting_private_candidate_proposals", dataset=name, current=phase, total=len(rows))
            groups.append([sample(old, name, row, condition, phase, cfg["sample_cap"], manifest.classes)
                           for condition in ("observed", "0.06")])
        tables[name], details[name] = fit_private(groups, old.tables[name]["utility"], cfg["minimum_sources"], cfg["minimum_pixels"])
        details[name]["source_ids"] = ids
        device_table = {key: value.cuda() for key, value in tables[name].items()}
        for level, row in validate_private(old, name, validation[name], stage, device_table).items():
            measurements[level][name] = row
        origin = next(k for k, v in reference["limit_grid"].items() if v == old.limits[name])
        if measurements[0.][name] != reference["miou"][origin][name]:
            raise ValueError(f"Zero private candidate strength did not reproduce RF120 for {name}.")
    levels, audit = amounts_by_domain(measurements, cfg["selection_tolerance"])
    evidence = stage / "calibration.json"
    save(evidence, {"training": details, "miou": measurements, "levels": levels, "audit": audit,
                    "selection_sha256": digest(split_path)})
    if any(levels.values()):
        package["semantic_expansion"]["private_calibration"] = {"levels": levels, "tables": tables}
    package["provenance"].update(semantic_expansion_private_source_sha256=digest(SOURCE),
                                 semantic_expansion_private_parent_sha256=previous["checkpoint_sha256"],
                                 semantic_expansion_private_evidence_sha256=digest(evidence),
                                 semantic_expansion_private_config_sha256=digest(run / "config.json"))
    checkpoint = stage / "weights/unified.pt"
    save_checkpoint(package, checkpoint)
    score = mean(audit[name][level]["score"] for name, level in levels.items())
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "levels": levels,
                                  "score": score, "checkpoint_sha256": digest(checkpoint)})
    state(stage, "complete", levels=levels)


@torch.inference_mode()
def review(run):
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load(run / "config.json")
    prior, old_path, original, _, sources, _ = inputs(run, cfg)
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    anchor, base_path, _ = verified_checkpoint(anchor_dir)
    selected, path, package = verified_checkpoint(run / "fit")
    update = package["semantic_expansion"].pop("private_calibration", None)
    files = {"source": SOURCE, "config": run / "config.json", "evidence": run / "fit/calibration.json"}
    evidence = load(files["evidence"])
    levels, _ = amounts_by_domain(evidence["miou"], cfg["selection_tolerance"])
    provenance = package["provenance"]
    if (levels != selected["levels"] or levels != evidence["levels"] or any(levels.values()) != (update is not None)
            or (update is not None and levels != update["levels"])
            or provenance["semantic_expansion_private_parent_sha256"] != prior["checkpoint_sha256"]
            or any(provenance[f"semantic_expansion_private_{k}_sha256"] != digest(f) for k, f in files.items())
            or not equal_state({k: v for k, v in package.items() if k != "provenance"},
                               {k: v for k, v in original.items() if k != "provenance"})):
        raise ValueError("Private proposal expansion changed frozen RF120 state.")
    for name, record in evidence["training"].items():
        sources_by_outcome = torch.tensor(record["source_counts"])
        population = torch.tensor(record["pair_counts"])
        support = ((sources_by_outcome[..., :2] >= cfg["minimum_sources"])
                   & (population[..., :2] >= cfg["minimum_pixels"])).all(-1)
        if (record["source_ids"] != sources[name]["source_ids"] or int(support.sum()) != record["fitted_pairs"]
                or (update is not None and not torch.equal(support, update["tables"][name]["supported"]))):
            raise ValueError(f"Private proposal support provenance changed for {name}.")
    reports = {"frozen": anchor, "risk_bounded": prior, "private_proposals": selected}
    paths = {"frozen": base_path, "risk_bounded": old_path, "private_proposals": path}
    pipes = {key: load_unified(value, reports[key]["checkpoint_sha256"], "cuda") for key, value in paths.items()}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
