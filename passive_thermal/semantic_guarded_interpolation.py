"""Select one semantic weight interpolation with per-domain validation floors."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .column_correction import digest
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_interpolation_study import interpolate, verified_checkpoint, verify_pair
from .semantic_margin_study import validation_panels
from .study import load, save
from .unified_inference import load_unified
from .unified_semantic_study import validation
from .unified_study import state


CONDITIONS = ("observed", "0.02", "0.04", "0.06")


def domain_scores(metrics):
    return {domain: {"observed": row["observed"],
                     "corrupt": mean(row[case] for case in CONDITIONS[1:])}
            for domain, row in metrics.items()}


def select(metrics, tolerance):
    baseline = domain_scores(metrics[0.])
    ranked = {}
    for amount, observations in metrics.items():
        groups = domain_scores(observations)
        deltas = {domain: {case: value - baseline[domain][case] for case, value in row.items()}
                  for domain, row in groups.items()}
        accepted = all(delta >= -tolerance for row in deltas.values() for delta in row.values())
        value = mean(.6 * row["observed"] + .4 * row["corrupt"] for row in groups.values())
        ranked[amount] = {"score": value, "accepted": accepted, "domain_deltas": deltas}
    chosen = max((amount for amount, row in ranked.items() if row["accepted"]),
                 key=lambda amount: (ranked[amount]["score"], -amount))
    return chosen, ranked


@torch.inference_mode()
def fit(run):
    stage = run / "fit"
    state(stage, "loading_guarded_interpolation")
    cfg = load(run / "config.json")
    base, path, initial = verified_checkpoint(run.parent / cfg["parent"])
    fine, _, updated = verified_checkpoint(run.parent / cfg["finetuned"])
    verify_pair(initial, updated)
    if updated["provenance"]["parent_checkpoint_sha256"] != base["checkpoint_sha256"]:
        raise ValueError("Interpolate only along the verified fine-tuning path.")
    split = run.parent / cfg["selection_splits"]
    panels = validation_panels(split)
    strengths = cfg["strengths"]
    if not set(strengths).issubset({0., .25, .5, .75, 1.}) or not {0., 1.}.issubset(strengths):
        raise ValueError("The exact interpolation endpoints must be included.")
    tolerance = cfg["selection_tolerance"]
    if not 0. <= tolerance <= .01:
        raise ValueError("A bounded validation tolerance is required.")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = load_unified(path, base["checkpoint_sha256"], "cuda")
    metrics = {}
    for amount in strengths:
        state(stage, "validating_guarded_interpolation", amount=amount)
        candidate = interpolate(initial["candidate"], updated["candidate"], amount)
        pipe.candidate.load_state_dict(candidate, strict=True)
        metrics[amount] = validation(pipe, panels, CONDITIONS, clip=False)
    amount, ranked = select(metrics, tolerance)
    evidence = stage / "calibration.json"
    save(evidence, {"amount": amount, "tolerance": tolerance, "ranked": ranked, "miou": metrics,
                    "selection_sha256": digest(split)})
    package = {**initial, "candidate": interpolate(initial["candidate"], updated["candidate"], amount),
               "provenance": {**initial["provenance"], "parent_checkpoint_sha256": base["checkpoint_sha256"],
                              "guarded_interpolation_end_sha256": fine["checkpoint_sha256"],
                              "guarded_interpolation_config_sha256": digest(run / "config.json"),
                              "guarded_interpolation_evidence_sha256": digest(evidence)},
               "step": fine["step"] if amount else initial["step"]}
    verify_pair(initial, package)
    output = stage / "weights/unified.pt"
    save_checkpoint(package, output)
    save(stage / "summary.json", {"status": "complete", "stage": "development_only", "amount": amount,
                                  "score": ranked[amount]["score"], "checkpoint_sha256": digest(output)})
    state(stage, "complete", amount=amount)


@torch.inference_mode()
def review(run):
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    base, base_path, initial = verified_checkpoint(parent)
    fine, _, end = verified_checkpoint(run.parent / cfg["finetuned"])
    choice, path, packaged = verified_checkpoint(run / "fit")
    verify_pair(initial, packaged)
    provenance = packaged["provenance"]
    if (provenance["parent_checkpoint_sha256"] != base["checkpoint_sha256"]
            or provenance["guarded_interpolation_end_sha256"] != fine["checkpoint_sha256"]
            or provenance["guarded_interpolation_config_sha256"] != digest(run / "config.json")
            or provenance["guarded_interpolation_evidence_sha256"] != digest(run / "fit/calibration.json")):
        raise ValueError("The interpolation inputs or selected evidence changed.")
    expected = interpolate(initial["candidate"], end["candidate"], choice["amount"])
    if any(not torch.equal(value, packaged["candidate"][k]) for k, value in expected.items()):
        raise ValueError("The packaged semantic tensors differ from the selected interpolation.")
    torch.backends.cuda.matmul.allow_tf32 = True
    reports = {"frozen": {"checkpoint_sha256": base["checkpoint_sha256"]}, "interpolated": choice}
    pipes = {"frozen": load_unified(base_path, base["checkpoint_sha256"], "cuda"),
             "interpolated": load_unified(path, choice["checkpoint_sha256"], "cuda")}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, base, parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
