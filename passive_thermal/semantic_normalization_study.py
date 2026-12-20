"""Recalibrate only the frozen semantic fusion BatchNorm using training images."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

import torch
from torch import nn

from .column_correction import digest
from .comparison_runtime import precision
from .data import known_offsets
from .native_context_study import review_fixed_protocol
from .run import save_checkpoint
from .semantic_interpolation_study import verified_checkpoint, verify_pair
from .semantic_margin_study import validation_panels
from .study import load, save
from .unified_inference import load_unified
from .unified_semantic_study import validation
from .unified_study import DATASETS, rows_for, state


BN_PREFIX = "backbone.fuse.1."
BUFFERS = (f"{BN_PREFIX}running_mean", f"{BN_PREFIX}running_var")


def mixed_moments(old_mean, old_var, new_mean, new_var, strength):
    if strength == 0.:
        return old_mean, old_var
    delta = new_mean - old_mean
    return (torch.lerp(old_mean, new_mean, strength),
            torch.lerp(old_var, new_var, strength) + strength * (1. - strength) * delta.square())


def training_sources(rows, count, seed, domain, excluded):
    if {row["id"] for row in rows} & excluded:
        raise ValueError(f"Normalization source overlaps the development split for {domain}.")
    ranked = sorted(rows, key=lambda row: sha256(f"{seed}:{domain}:{row['id']}".encode()).digest())
    if count < 1 or len(ranked) < count:
        raise ValueError(f"Invalid calibration source count for {domain}.")
    return ranked[:count]


@torch.inference_mode()
def estimate(pipe, run, groups, conditions):
    layer = pipe.candidate.backbone.fuse[1]
    if not isinstance(layer, nn.BatchNorm2d) or layer.training:
        raise ValueError("Expected the frozen semantic fusion BatchNorm.")
    samples = []

    def collect(_layer, args):
        var, center = torch.var_mean(args[0].float(), dim=(-2, -1), correction=0)
        center = center.double().cpu()
        samples.append(torch.stack((center, var.double().cpu() + center.square()), dim=0))

    handle = layer.register_forward_pre_hook(collect)
    moments = {}
    try:
        for domain, rows in groups.items():
            state(run, "estimating_fusion_statistics", dataset=domain, images=len(rows))
            samples.clear()
            for index, row in enumerate(rows):
                clean = row["image"][None].cuda().float()
                level = conditions[index % len(conditions)]
                r, c = known_offsets(*clean.shape[-2:], level, f"semantic-bn:{row['id']}")[0]
                degraded = clean + (r[:, None] + c[None, :]).to(clean)
                with precision():
                    corrected = pipe(torch.cat((clean, degraded)))
                    pipe.candidate.segment(corrected, domain)
            collected = torch.cat(samples, dim=1)
            if collected.shape[1] != 2 * len(rows) or not torch.isfinite(collected).all():
                raise RuntimeError(f"Invalid fusion moments for {domain}.")
            moments[domain] = collected.mean(dim=1)
    finally:
        handle.remove()
    global_mean, second = torch.stack(tuple(moments.values())).mean(dim=0)
    return global_mean, (second - global_mean.square()).clamp_min(0.), moments


@torch.inference_mode()
def fit(run):
    cfg = load(run / "config.json")
    fitted = run / "fit"
    state(fitted, "loading_fusion_statistics")
    parent, path, bundle = verified_checkpoint(run.parent / cfg["parent"])
    selection_path = run.parent / cfg["selection_splits"]
    selected = validation_panels(selection_path)
    split = load(selection_path)
    if not set(cfg["strengths"]).issubset((0., .125, .25, .5, 1.)) or 0. not in cfg["strengths"]:
        raise ValueError("The normalization study requires the zero-strength control.")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = load_unified(path, parent["checkpoint_sha256"], "cuda")
    evidence = load(run.parent / cfg["matched_protocol"] / "summary.json")
    if evidence["checkpoint_sha256"] != parent["checkpoint_sha256"]:
        raise ValueError("The matched protocol uses a different calibration parent.")
    groups = {}
    for domain in DATASETS:
        excluded = set(split[domain]["validation"])
        excluded.update(source for item in evidence["thermal"][domain].values() for source in item["source_ids"])
        _, rows = rows_for(domain, "train")
        groups[domain] = training_sources(rows, cfg["images_per_domain"], cfg["seed"], domain, excluded)
    center, variance, moments = estimate(pipe, fitted, groups, cfg["noise_levels"])
    before = tuple(bundle["candidate"][key] for key in BUFFERS)
    layer = pipe.candidate.backbone.fuse[1]
    trials, tables = {}, {}
    for strength in cfg["strengths"]:
        state(fitted, "validating_fusion_statistics", strength=strength)
        tables[strength] = mixed_moments(*before, center.to(before[0]), variance.to(before[1]), strength)
        layer.running_mean.copy_(tables[strength][0])
        layer.running_var.copy_(tables[strength][1])
        metrics = validation(pipe, selected, conditions=("observed", "0.02", "0.04", "0.06"), clip=False)
        score = .6 * mean(x["observed"] for x in metrics.values()) + .4 * mean(
            value for domain in metrics.values() for key, value in domain.items() if key != "observed")
        trials[strength] = {"score": score, "miou": metrics}
    strength = max(trials, key=lambda value: (trials[value]["score"], -value))
    evidence_path = fitted / "calibration.json"
    save(evidence_path, {
        "source_ids": {k: [row["id"] for row in group] for k, group in groups.items()},
        "selection_sha256": digest(selection_path), "strength": strength, "trials": trials,
        "domain_center_variance": {d: [m[0].tolist(), (m[1] - m[0].square()).clamp_min(0.).tolist()]
                                   for d, m in moments.items()},
    })
    provenance = {**bundle["provenance"], "parent_checkpoint_sha256": parent["checkpoint_sha256"],
                  "fusion_normalization_source_sha256": digest(Path(__file__)),
                  "fusion_normalization_evidence_sha256": digest(evidence_path),
                  "fusion_normalization_config_sha256": digest(run / "config.json")}
    result = {**bundle, "candidate": {**bundle["candidate"], **dict(zip(BUFFERS, tables[strength], strict=True))},
              "provenance": provenance}
    verify_pair(bundle, result)
    target = fitted / "weights/unified.pt"
    save_checkpoint(result, target)
    save(fitted / "summary.json", {"status": "complete", "stage": "development_only", "strength": strength,
                                  "score": trials[strength]["score"], "checkpoint_sha256": digest(target)})
    state(fitted, "complete", strength=strength)


@torch.inference_mode()
def review(run):
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    reference, base_path, base = verified_checkpoint(parent)
    chosen, chosen_path, candidate = verified_checkpoint(run / "fit")
    verify_pair(base, candidate)
    saved = candidate["provenance"]
    if (saved["parent_checkpoint_sha256"] != reference["checkpoint_sha256"]
            or saved["fusion_normalization_source_sha256"] != digest(Path(__file__))
            or saved["fusion_normalization_config_sha256"] != digest(run / "config.json")
            or saved["fusion_normalization_evidence_sha256"] != digest(run / "fit/calibration.json")):
        raise ValueError("Fusion normalization calibration provenance changed.")
    if any(not torch.equal(value, candidate["candidate"][key])
           for key, value in base["candidate"].items() if key not in BUFFERS):
        raise ValueError("Fusion normalization changed an unapproved tensor.")
    torch.backends.cuda.matmul.allow_tf32 = True
    reports = {"frozen": {"checkpoint_sha256": reference["checkpoint_sha256"]}, "recalibrated": chosen}
    pipes = {"frozen": load_unified(base_path, reference["checkpoint_sha256"], "cuda"),
             "recalibrated": load_unified(chosen_path, chosen["checkpoint_sha256"], "cuda")}
    split = load(run.parent / cfg["selection_splits"])
    review_fixed_protocol(run, cfg, split, reports, pipes, reference, parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"fit": fit, "review": review}[args.mode](args.run.resolve())
