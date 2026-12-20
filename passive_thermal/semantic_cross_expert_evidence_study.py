"""Calibrate conditional evidence while keeping the proposed label and risk rule fixed."""

import argparse
from pathlib import Path

import torch

from .column_correction import digest
from .comparison_runtime import precision
from .development_protocol_study import ImageScore, protocol_input
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_calibration_support_study import candidates, inputs
from .semantic_candidate_detail_study import fit_response
from .semantic_candidate_private_study import stratified_proposals
from .semantic_cross_expert_evidence import cross_expert_inputs, select_with_response
from .semantic_guarded_interpolation import CONDITIONS, select
from .semantic_interpolation_study import equal_state, verified_checkpoint
from .semantic_margin_study import validation_panels
from .study import load, save
from .unified_inference import load_unified
from .unified_study import add_segmentation, state


DOSES = (0., .25, .5, .75, 1.)
SOURCES = ("semantic_cross_expert_evidence.py", "semantic_external_reflection.py")


@torch.no_grad()
def sample(pipe, name, row, case, phase, cap, classes):
    with precision():
        _, _, (old, proposed, different, features, response) = cross_expert_inputs(pipe, protocol_input(row, case), name)
    joint = torch.cat((features, response.unsqueeze(-1)), dim=-1)
    left, right, values, labels, masses, population = stratified_proposals(
        old, proposed, different, joint, row["label"], phase, cap, classes)
    supported = pipe.tables[name]["supported"]
    keep = supported[left, right]
    return (left[keep], right[keep], values[keep, :4], values[keep, 4], labels[keep], masses[keep],
            population[supported].sum(0))


@torch.inference_mode()
def validate(control, name, group, weight, stage):
    classes, rows = group
    pipe = control.control
    table, level, limit = pipe.tables[name], pipe.levels[name], pipe.base.limits[name]
    result = {dose: {} for dose in DOSES}
    decisions = {dose: {} for dose in DOSES}
    for case in CONDITIONS:
        state(stage, "validating_conditioned_expert_evidence", dataset=name, condition=case)
        meters = {dose: ImageScore(classes) for dose in DOSES}
        counts = {dose: [0, 0] for dose in DOSES}
        for index, row in enumerate(rows):
            raw = protocol_input(row, case)
            with precision():
                image, primary, fields = cross_expert_inputs(pipe, raw, name)
                results = {dose: select_with_response(primary, *fields, table, level, limit, weight, dose)
                           for dose in DOSES}
                if index == 0:
                    original, logits = control(raw, name)
                    if not torch.equal(original, image) or not torch.equal(logits, results[0.]):
                        raise ValueError(f"The zero-evidence arm changed RF133 in {name}/{case}.")
            if case == "observed" and not torch.equal(image, raw):
                raise ValueError(f"The unchanged restoration path failed exact fallback for {name}.")
            target = row["label"].cuda()
            valid = target != 255
            baseline_correct = (results[0.][0].argmax(0) == target) & valid
            for dose, logits in results.items():
                add_segmentation(meters[dose], logits, row["label"])
                if dose:
                    current_correct = (logits[0].argmax(0) == target) & valid
                    counts[dose][0] += int((current_correct & ~baseline_correct).sum())
                    counts[dose][1] += int((~current_correct & baseline_correct).sum())
        for dose, meter in meters.items():
            result[dose][case] = meter.result()["miou"]
            decisions[dose][case] = counts[dose]
    return result, decisions


def fit(run):
    stage = run / "fit"
    state(stage, "loading_cross_expert_evidence")
    cfg = load(run / "config.json")
    prior, path, package, archived = inputs(run, cfg)
    split_path = run.parent / cfg["selection_splits"]
    split, panels = load(split_path), validation_panels(split_path)
    matched = load(run.parent / cfg["matched_protocol"] / "summary.json")
    torch.backends.cuda.matmul.allow_tf32 = True
    control = load_unified(path, prior["checkpoint_sha256"], "cuda")
    pipe = control.control
    weights, strengths, records = {}, {}, {}
    for name in cfg["domains"]:
        old = archived["training"]["unip_s"][name]
        classes, dataset, indices, ids = candidates(name, split, matched, cfg["seed"], old["source_ids"])
        samples = []
        for phase, index in enumerate(indices[:len(old["source_ids"])]):
            if phase % 8 == 0:
                state(stage, "extracting_cross_expert_margin", dataset=name, current=phase, total=len(old["source_ids"]))
            row = dataset[index]
            samples.extend(sample(pipe, name, row, case, phase, cfg["sample_cap"], classes)
                           for case in ("observed", "0.06"))
        weights[name], audit = fit_response(samples, pipe.tables[name])
        if any(audit[k] != old[k] for k in ("sampled_counts", "population_counts")):
            raise ValueError(f"The new covariate changed the original calibration population for {name}.")
        values, decisions = validate(control, name, panels[name], weights[name].cuda(), stage)
        if values[0.] != archived["miou"]["unip_s"][str(pipe.levels[name])][name]:
            raise ValueError(f"The RF133 control no longer reproduces four validation scores for {name}.")
        strengths[name], selection = select({a: {name: m} for a, m in values.items()}, cfg["selection_tolerance"])
        records[name] = {"source_ids": ids[:len(old["source_ids"])], "training": audit, "miou": values,
                         "validation": selection, "weights": weights[name].tolist(), "prediction_changes": decisions}
    proof = stage / "calibration.json"
    save(proof, {"domains": records, "strengths": strengths, "selection_sha256": digest(split_path),
                 "change_order": ["repair", "harm"]})
    package["semantic_cross_expert_evidence"] = {"strengths": strengths, "weights": weights}
    package["provenance"].update(cross_expert_sources_sha256={name: digest(Path(__file__).with_name(name)) for name in SOURCES},
                                 cross_expert_parent_sha256=prior["checkpoint_sha256"],
                                 cross_expert_config_sha256=digest(run / "config.json"),
                                 cross_expert_evidence_sha256=digest(proof))
    checkpoint = stage / "weights/unified.pt"
    save_checkpoint(package, checkpoint)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "strengths": strengths,
                                  "checkpoint_sha256": digest(checkpoint)})
    state(stage, "complete", selected=strengths)


def review(run):
    cfg = load(run / "config.json")
    prior, prior_path, original, archived = inputs(run, cfg)
    selected, path, package = verified_checkpoint(run / "fit")
    proof = run / "fit/calibration.json"
    data = load(proof)
    split = run.parent / cfg["selection_splits"]
    route = package.pop("semantic_cross_expert_evidence")
    hashes = {"parent": prior["checkpoint_sha256"], "config": digest(run / "config.json"), "evidence": digest(proof)}
    if (data["selection_sha256"] != digest(split)
            or any(package["provenance"][f"cross_expert_{k}_sha256"] != value for k, value in hashes.items())
            or any(d != route["strengths"] for d in (selected["strengths"], data["strengths"]))
            or not equal_state({k: v for k, v in package.items() if k != "provenance"},
                               {k: v for k, v in original.items() if k != "provenance"})):
        raise ValueError("Cross-expert evidence changed the three-task base checkpoint.")
    for name in cfg["domains"]:
        record = data["domains"][name]
        old = archived["training"]["unip_s"][name]
        strength, _ = select({float(a): {name: m} for a, m in record["miou"].items()}, cfg["selection_tolerance"])
        if (strength != route["strengths"][name] or record["weights"] != route["weights"][name].tolist()
                or record["source_ids"] != old["source_ids"]
                or any(record["training"][k] != old[k] for k in ("sampled_counts", "population_counts"))):
            raise ValueError(f"Cross-expert fitting evidence differs from the verified original population in {name}.")
    torch.backends.cuda.matmul.allow_tf32 = True
    anchor_dir = run.parent / cfg["matched_protocol"] / "calibration"
    anchor, anchor_path, _ = verified_checkpoint(anchor_dir)
    reports = {"frozen": anchor, "rf133": prior, "conditional": selected}
    paths = {"frozen": anchor_path, "rf133": prior_path, "conditional": path}
    pipes = {key: load_unified(paths[key], report["checkpoint_sha256"], "cuda") for key, report in reports.items()}
    review_fixed_protocol(run, cfg, load(split), reports, pipes, anchor, anchor_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
