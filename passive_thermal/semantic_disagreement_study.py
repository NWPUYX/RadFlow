"""Fit a two-proposal semantic readout from matched training observations."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .column_correction import digest
from .comparison_runtime import precision
from .development_protocol_study import ImageScore, matched_model, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_disagreement import REFERENCE, proposals, scores_from_proposals
from .semantic_guarded_interpolation import CONDITIONS, select
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .semantic_normalization_study import training_sources
from .study import load, save
from .unified_inference import load_unified
from .unified_study import DATASETS, add_segmentation, rows_for, state


DEPENDENCIES = ("semantic_disagreement.py", "comparison_segmentation.py")


@torch.no_grad()
def training_sample(pipe, external, domain, row, condition, phase, cap, diagnostics=None, proposer=proposals,
                    view_evaluator=None):
    raw = protocol_input(row, condition)
    with precision():
        corrected, initial = pipe(raw, domain)
        if view_evaluator is None:
            alternate = external(corrected)
        else:
            left, right, features = view_evaluator(external, corrected, initial, pipe, domain)
    if view_evaluator is None:
        left, right, features = proposer(initial, alternate)
    target = row["label"].to(left.device).flatten()
    left, right = left.flatten(), right.flatten()
    right_correct = right == target
    useful = (left != right) & (target != 255) & (right_correct | (left == target))
    if diagnostics is not None:
        valid = target != 255
        disagreement = (left != right) & valid
        diagnostics += torch.stack((
            valid.sum(), ((left == target) & valid).sum(), (right_correct & valid).sum(),
            disagreement.sum(), useful.sum(), (disagreement & right_correct).sum()))
    group = 2 * target + right_correct.long()
    selected = []
    for key in group[useful].unique():
        positions = torch.where(useful & (group == key))[0]
        amount = min(len(positions), cap)
        steps = torch.arange(amount, device=positions.device) * len(positions) // amount
        selected.append(positions[(steps + phase) % len(positions)])
    at = torch.cat(selected) if selected else left[:0]
    return left[at], right[at], features.reshape(-1, features.size(-1))[at], right_correct[at], target[at]


def fit_gate(samples, classes):
    left, right, features, correct, target = (torch.cat(values) for values in zip(*samples, strict=True))
    if not len(target) or not correct.any() or correct.all():
        raise ValueError("Both models must contribute distinct correct proposals on training images.")
    sample_counts = target.bincount(minlength=classes)
    pair_counts = (2 * (classes * left + right) + correct.long()).bincount(minlength=2 * classes ** 2)
    pair_counts = pair_counts.reshape(classes, classes, 2)
    supported = (pair_counts >= 2).all(dim=-1) & (pair_counts.sum(dim=-1) >= 12)
    weights = sample_counts[target].float().rsqrt()
    weights /= weights.sum()
    linear = torch.zeros(features.size(-1), device=features.device, requires_grad=True)
    bias = torch.zeros((classes, classes), device=features.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([linear, bias], max_iter=35, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        odds = (features * linear).sum(dim=-1) + bias[left, right]
        loss = (weights * F.binary_cross_entropy_with_logits(odds, correct.float(), reduction="none")).sum()
        loss = loss + .001 * linear.square().mean() + .02 * bias.square().mean()
        loss.backward()
        return loss

    optimizer.step(objective)
    if not linear.isfinite().all() or not bias.isfinite().all() or not supported.any():
        raise ValueError("The semantic disagreement calibration has insufficient finite support.")
    return {"weight": linear.detach().cpu(), "bias": bias.detach().cpu(), "supported": supported.cpu()}, {
        "sampled_pixels_by_class": sample_counts.tolist(), "outcomes_by_proposal": pair_counts.tolist()}


@torch.inference_mode()
def validate(pipe, expert, name, examples, table, strengths, stage, proposer=proposals, view_evaluator=None):
    classes, rows = examples
    values = {amount: {} for amount in strengths}
    params = {key: tensor.cuda() for key, tensor in table.items()}
    for cond in CONDITIONS:
        state(stage, "validating_proposal_gate", dataset=name, condition=cond)
        meters = {amount: ImageScore(classes) for amount in strengths}
        for row in rows:
            raw = protocol_input(row, cond)
            with precision():
                corrected, scores = pipe(raw, name)
                if view_evaluator is None:
                    alternative = expert(corrected)
                else:
                    current, proposed, features = view_evaluator(expert, corrected, scores, pipe, name)
            if view_evaluator is None:
                current, proposed, features = proposer(scores, alternative)
            for amount, metric in meters.items():
                logits = scores_from_proposals(scores, current, proposed, features, params, amount)
                add_segmentation(metric, logits, row["label"])
        for amount, meter in meters.items():
            values[amount][cond] = meter.result()["miou"]
    return values


def fit(run):
    stage = run / "fit"
    state(stage, "loading_proposal_gate")
    cfg = load(run / "config.json")
    diagnostic = run.parent / cfg["diagnostic"]
    evidence = load(diagnostic)
    parent, path, bundle = verified_checkpoint(run.parent / cfg["parent"])
    reference = load(run.parent / cfg["matched_protocol"] / "summary.json")
    if (evidence["checkpoint_sha256"] != parent["checkpoint_sha256"] or evidence["reference"] != REFERENCE
            or bundle["provenance"]["parent_checkpoint_sha256"] != reference["checkpoint_sha256"]):
        raise ValueError("The paired proposal calibration needs the same RF107 and correction as RF108.")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = load_unified(path, parent["checkpoint_sha256"], "cuda")
    split = run.parent / cfg["selection_splits"]
    split_data = load(split)
    selection = validation_panels(split)
    amounts = cfg["strengths"]
    if 0. not in amounts or any(not 0. <= amount <= 1. for amount in amounts):
        raise ValueError("The proposal strengths must include exact fallback.")
    tables, refs, records = {}, {}, {}
    metrics = {amount: {} for amount in amounts}
    for name in DATASETS:
        manifest, rows = rows_for(name, "train")
        excluded = set(split_data[name]["validation"])
        excluded.update(source for panel in reference["thermal"][name].values() for source in panel["source_ids"])
        sites = training_sources(rows, cfg["images_per_domain"], cfg["seed"], name, excluded)
        expert, refs[name] = matched_model(REFERENCE, name, manifest.classes)
        if refs[name] != evidence["reference_sha256"][name]:
            raise ValueError("The independent checkpoint no longer matches its diagnostic.")
        samples = []
        for index, row in enumerate(sites):
            if index % 16 == 0:
                state(stage, "extracting_matched_proposals", dataset=name, current=index, total=len(sites))
            for cond in ("observed", "0.06"):
                samples.append(training_sample(pipe, expert, name, row, cond, index, cfg["sample_cap"]))
        tables[name], records[name] = fit_gate(samples, manifest.classes)
        records[name]["training_sources"] = [row["id"] for row in sites]
        for amount, data in validate(pipe, expert, name, selection[name], tables[name], amounts, stage).items():
            metrics[amount][name] = data
        del expert
    amount, ranking = select(metrics, cfg["selection_tolerance"])
    report = stage / "calibration.json"
    save(report, {"training": records, "ranked": ranking, "miou": metrics, "amount": amount, "reference_sha256": refs,
                  "selection_sha256": digest(split)})
    table_path = stage / "weights/gate_tables.pt"
    save_checkpoint(tables, table_path)
    sources = {name: digest(Path(__file__).with_name(name)) for name in DEPENDENCIES}
    result = {**bundle, "provenance": {**bundle["provenance"], "semantic_disagreement_sources": sources,
              "semantic_disagreement_parent_sha256": parent["checkpoint_sha256"],
              "semantic_disagreement_diagnostic_sha256": digest(diagnostic),
              "semantic_disagreement_config_sha256": digest(run / "config.json"),
              "semantic_disagreement_evidence_sha256": digest(report),
              "semantic_disagreement_tables_sha256": digest(table_path)}}
    if amount:
        result["semantic_disagreement"] = {"amount": amount, "tables": tables, "reference_sha256": refs}
    output = stage / "weights/unified.pt"
    save_checkpoint(result, output)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "amount": amount,
                                  "score": ranking[amount]["score"], "checkpoint_sha256": digest(output)})
    state(stage, "complete", amount=amount)


@torch.inference_mode()
def review(run):
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load(run / "config.json")
    parent_dir = run.parent / cfg["parent"]
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    parent, path, original = verified_checkpoint(parent_dir)
    anchor, anchor_path, _ = verified_checkpoint(anchor_dir)
    chosen, chosen_path, bundle = verified_checkpoint(run / "fit")
    extension = bundle.pop("semantic_disagreement", None)
    source = bundle["provenance"]
    if not equal_state({k: v for k, v in original.items() if k != "provenance"},
                       {k: v for k, v in bundle.items() if k != "provenance"}):
        raise ValueError("The disagreement calibration changed an existing model weight.")
    if source["semantic_disagreement_parent_sha256"] != parent["checkpoint_sha256"]:
        raise ValueError("The selected disagreement calibration changed its frozen parent.")
    for key, file in (("config", run / "config.json"), ("diagnostic", run.parent / cfg["diagnostic"]),
                      ("evidence", run / "fit/calibration.json"), ("tables", run / "fit/weights/gate_tables.pt")):
        if source[f"semantic_disagreement_{key}_sha256"] != digest(file):
            raise ValueError(f"The disagreement calibration changed its {key}.")
    if chosen["amount"] and (extension is None or extension["amount"] != chosen["amount"] or not equal_state(
            extension["tables"], torch.load(run / "fit/weights/gate_tables.pt", weights_only=True, map_location="cpu"))):
        raise ValueError("The packaged disagreement selector differs from the selected fit.")
    if chosen["amount"] == 0. and extension is not None:
        raise ValueError("The selected fallback requires exact single-model behavior.")
    reports = {"frozen": anchor, "original_ranked": parent, "gated": chosen}
    pipes = {"frozen": load_unified(anchor_path, anchor["checkpoint_sha256"], "cuda"),
             "original_ranked": load_unified(path, parent["checkpoint_sha256"], "cuda"),
             "gated": load_unified(chosen_path, chosen["checkpoint_sha256"], "cuda")}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
