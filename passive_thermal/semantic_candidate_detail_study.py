"""Test low-pass response while freezing RF120's reliability model and decision."""

import argparse
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .column_correction import digest
from .comparison_runtime import precision
from .development_protocol_study import ImageScore, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_candidate_detail import detail_inputs, select_detail
from .semantic_candidate_expansion import FEATURES
from .semantic_candidate_outcomes import OUTCOMES, outcome_logits
from .semantic_candidate_slopes_study import inputs
from .semantic_domain_disagreement_study import amounts_by_domain
from .semantic_guarded_interpolation import CONDITIONS
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .semantic_transition_study import calibration_rows
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, add_segmentation, state


SOURCE = Path(__file__).with_name("semantic_candidate_detail.py")
LEVELS = (0., .25, .5, .75, 1.)


@torch.no_grad()
def sample(pipe, domain, row, case, phase, cap, supported):
    raw = protocol_input(row, case)
    with precision():
        _, _, incumbent, candidates, shared, features, signal = detail_inputs(pipe, raw, domain)
    truth = row["label"].to(incumbent.device)[None, None].expand_as(candidates).flatten()
    reference = incumbent[:, None].expand_as(candidates).flatten()
    candidates = candidates.flatten()
    eligible = shared.flatten() & (truth != 255) & supported[reference, candidates]
    outcome = torch.where(candidates == truth, 0, torch.where(reference == truth, 1, 2))
    groups = OUTCOMES * reference + outcome
    points, masses = [], []
    for group in groups[eligible].unique():
        positions = torch.where(eligible & (groups == group))[0]
        taken = min(len(positions), cap)
        steps = torch.arange(taken, device=positions.device) * len(positions) // taken
        points.append(positions[(steps + phase) % len(positions)])
        masses.append(torch.full((taken,), len(positions) / taken, dtype=torch.float64, device=positions.device))
    chosen = torch.cat(points) if points else reference[:0]
    mass = torch.cat(masses) if masses else features.new_empty(0, dtype=torch.float64)
    return reference[chosen], candidates[chosen], features.reshape(-1, FEATURES)[chosen], signal.flatten()[chosen], \
        outcome[chosen], mass, outcome[eligible].bincount(minlength=OUTCOMES)


def fit_response(samples, table, *, balance_label_pairs=False):
    fields = tuple(zip(*samples, strict=True))
    incumbent, candidate, features, signal, outcome, mass = (torch.cat(items) for items in fields[:6])
    counts = torch.stack(fields[-1]).sum(0)
    weights = signal.new_zeros(OUTCOMES, dtype=torch.float32, requires_grad=True)
    if not len(signal) or not signal.isfinite().all() or (counts == 0).any():
        raise ValueError("The low-pass calibration requires finite evidence for all three outcomes.")
    if not torch.allclose(mass.new_zeros(OUTCOMES).scatter_add_(0, outcome, mass), counts.double(),
                          rtol=1.e-10, atol=1.e-6):
        raise ValueError("Candidate sample weights must reproduce the original population.")
    if balance_label_pairs:
        classes = len(table["supported"])
        pair = incumbent * classes + candidate
        pair_mass = mass.new_zeros(classes ** 2).scatter_add_(0, pair, mass)
        mass = mass / pair_mass[pair].sqrt()
    mass /= mass.sum()
    logits = outcome_logits(features, incumbent, candidate, table["weight"], table["bias"])
    optimizer = torch.optim.LBFGS([weights], max_iter=35, line_search_fn="strong_wolfe")

    def loss():
        updated = logits + signal[:, None] * weights
        return (mass * F.cross_entropy(updated, outcome, reduction="none")).sum()

    def objective():
        optimizer.zero_grad()
        value = loss() + .01 * weights.square().mean()
        value.backward()
        return value

    initial = loss().item()
    optimizer.step(objective)
    final = loss().item()
    if not weights.isfinite().all() or final > initial + 1.e-7:
        raise ValueError("The extra feature failed its held-out calibration likelihood check.")
    evidence = {"population_counts": counts.tolist(), "sampled_counts": outcome.bincount(minlength=OUTCOMES).tolist(),
                "initial_log_loss": initial, "updated_log_loss": final,
                "mean_absolute_signal": float((mass * signal.abs()).sum())}
    return weights.detach().cpu(), evidence


@torch.inference_mode()
def validate_detail(pipe, domain, group, stage, table, weight, amount, limit):
    classes, rows = group
    results = {level: {} for level in LEVELS}
    for case in CONDITIONS:
        state(stage, "validating_lowpass_candidate_response", dataset=domain, condition=case)
        scores = {level: ImageScore(classes) for level in LEVELS}
        for row in rows:
            raw = protocol_input(row, case)
            with precision():
                _, primary, *evidence = detail_inputs(pipe, raw, domain)
            for level, metric in scores.items():
                pred = select_detail(primary, *evidence, table, amount, limit, weight, level)
                add_segmentation(metric, pred, row["label"])
        for level, metric in scores.items():
            results[level][case] = metric.result()["miou"]
    return results


def fit(run):
    stage = run / "fit"
    state(stage, "loading_lowpass_candidate_response")
    cfg = load(run / "config.json")
    prior, path, package, reference, previous_sources, counts = inputs(run, cfg)
    torch.backends.cuda.matmul.allow_tf32 = True
    old = load_unified(path, prior["checkpoint_sha256"], "cuda")
    split_path = run.parent / cfg["selection_splits"]
    split, selection = load(split_path), validation_panels(split_path)
    physical = load(run.parent / cfg["matched_protocol"] / "summary.json")
    metrics, weights, details = {level: {} for level in LEVELS}, {}, {}
    for name in DATASETS:
        blocked = set(split[name]["validation"])
        blocked.update(source for panel in physical["thermal"][name].values() for source in panel["source_ids"])
        _, rows = calibration_rows(name, "val", cfg["images_per_domain"], cfg["seed"], set(), blocked)
        ids = [row["id"] for row in rows]
        if ids != previous_sources[name]["source_ids"] or ids != counts[name]["source_ids"]:
            raise ValueError(f"The low-pass response must replay the same disjoint source images for {name}.")
        samples = []
        table = old.tables[name]
        for phase, row in enumerate(rows):
            if phase % 16 == 0:
                state(stage, "extracting_lowpass_candidate_response", dataset=name, current=phase, total=len(rows))
            for case in ("observed", "0.06"):
                samples.append(sample(old.base, name, row, case, phase, cfg["sample_cap"], table["supported"]))
        weights[name], details[name] = fit_response(samples, table)
        details[name]["source_ids"] = ids
        if any(details[name][key] != counts[name][key] for key in ("population_counts", "sampled_counts")):
            raise ValueError(f"Low-pass evidence changed proposal sampling for {name}.")
        amount, limit = old.amounts[name], old.limits[name]
        for level, scores in validate_detail(old.base, name, selection[name], stage, table, weights[name].cuda(),
                                             amount, limit).items():
            metrics[level][name] = scores
        previous = next(key for key, value in reference["limit_grid"].items() if value == limit)
        if metrics[0.][name] != reference["miou"][previous][name]:
            raise ValueError(f"Zero low-pass weight did not reproduce RF120 validation for {name}.")
    levels, audit = amounts_by_domain(metrics, cfg["selection_tolerance"])
    evidence = stage / "calibration.json"
    save(evidence, {"training": details, "levels": levels, "audit": audit, "miou": metrics,
                    "selection_sha256": digest(split_path)})
    if any(levels.values()):
        package["semantic_expansion"]["detail_calibration"] = {"levels": levels, "weights": weights}
    package["provenance"].update(semantic_expansion_detail_source_sha256=digest(SOURCE),
                                 semantic_expansion_detail_parent_sha256=prior["checkpoint_sha256"],
                                 semantic_expansion_detail_evidence_sha256=digest(evidence),
                                 semantic_expansion_detail_config_sha256=digest(run / "config.json"))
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
    prior, old_path, original, _, sources, counts = inputs(run, cfg)
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    anchor, base_path, _ = verified_checkpoint(anchor_dir)
    selected, path, package = verified_checkpoint(run / "fit")
    update = package["semantic_expansion"].pop("detail_calibration", None)
    files = {"source": SOURCE, "config": run / "config.json", "evidence": run / "fit/calibration.json"}
    evidence = load(files["evidence"])
    levels, _ = amounts_by_domain(evidence["miou"], cfg["selection_tolerance"])
    provenance = package["provenance"]
    if (levels != selected["levels"] or levels != evidence["levels"] or any(levels.values()) != (update is not None)
            or (update is not None and levels != update["levels"])
            or provenance["semantic_expansion_detail_parent_sha256"] != prior["checkpoint_sha256"]
            or any(provenance[f"semantic_expansion_detail_{k}_sha256"] != digest(f) for k, f in files.items())
            or not equal_state({k: v for k, v in package.items() if k != "provenance"},
                               {k: v for k, v in original.items() if k != "provenance"})):
        raise ValueError("The candidate low-pass response changed frozen RF120 state.")
    for name, record in evidence["training"].items():
        if (record["source_ids"] != sources[name]["source_ids"]
                or any(record[key] != counts[name][key] for key in ("population_counts", "sampled_counts"))):
            raise ValueError(f"The candidate low-pass sample provenance changed for {name}.")
    reports = {"frozen": anchor, "risk_bounded": prior, "lowpass_response": selected}
    paths = {"frozen": base_path, "risk_bounded": old_path, "lowpass_response": path}
    pipes = {key: load_unified(value, reports[key]["checkpoint_sha256"], "cuda") for key, value in paths.items()}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
