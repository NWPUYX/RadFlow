"""Train and validate one RadFlow checkpoint on disjoint public development splits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .column_correction import digest, load_development, window
from .column_mean_study import radiometric_components
from .comparison_restoration import RF06, RF19, ROOT, make_model
from .comparison_runtime import precision
from .comparison_segmentation import make_segmentation, rows_for, split_manifest
from .data import known_offsets
from .gain_eval import reference_masks
from .gain_study import statistics
from .metrics import SegmentationMetrics
from .public_destripe import generate_author_default
from .run import save_checkpoint
from .study import load, save
from .unified_radflow import UnifiedRadFlow, axis_terms, projection, propose, reference


DATASETS = ("mfnet", "soda", "fmb")
COMPARISON = ROOT / "runs/Comparison-20261208"
ENCODER = RF06 / "initial/mit-b0.pth"
CONDITIONS = ("observed", "0.02", "0.04", "0.06")
DEVICE = "cuda"


def checkpoint_path(run, step):
    return run / "weights" / f"step-{step:06}.pt"


def state(run, phase, **fields):
    log = run / "logs" / "progress.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "state": phase, **fields}) + "\n")
    save(run / "status.json", {"state": phase, "console_log": str(log), **fields})


def choose_rows(rows, count, salt):
    rng = np.random.default_rng(salt)
    chosen = sorted(rng.choice(len(rows), size=min(count, len(rows)), replace=False))
    return [rows[index] for index in chosen]


def crop_rows(rows, rng, batch, patch, *, anchors=None, anchor_rng=None):
    images, labels = [], []
    for slot, index in enumerate(rng.integers(len(rows), size=batch)):
        row = rows[index]
        y, x = [int(rng.integers(max(0, length - patch) + 1)) for length in row["image"].shape[-2:]]
        flip = rng.random() < 0.5
        if anchors is not None and slot in anchors:
            row_index, target_y, target_x = anchors[slot]
            row = rows[row_index]
            y, x = [int(anchor_rng.integers(max(0, coordinate - patch + 1),
                                           min(coordinate, max(0, length - patch)) + 1))
                    for coordinate, length in zip((target_y, target_x), row["image"].shape[-2:], strict=True)]
        image, target = row["image"], row["label"]
        height, width = image.shape[-2:]
        padding = (0, max(0, patch - width), 0, max(0, patch - height))
        if any(padding):
            image = F.pad(image, padding, mode="replicate")
            target = F.pad(target, padding, value=255)
        image, target = image[..., y:y + patch, x:x + patch], target[y:y + patch, x:x + patch]
        if flip:
            image, target = image.flip(-1), target.flip(-1)
        images.append(image)
        labels.append(target)
    return torch.stack(images).to(DEVICE, torch.float32), torch.stack(labels).to(DEVICE)


def crop_restoration(images, rng, batch, patch):
    height, width = images.shape[-2:]
    candidates = []
    for frame in rng.integers(len(images), size=batch):
        y, x = int(rng.integers(height - patch + 1)), int(rng.integers(width - patch + 1))
        candidates.append(images[frame, :, y:y + patch, x:x + patch])
    return torch.stack(candidates)


def augment(clean, rng, *, affine, condition=None):
    """Draw controlled paired views, including exact clean negatives."""
    images, dirty = [], []
    for index, source in enumerate(clean):
        case = condition if condition is not None else index % 4
        if case == 0:
            observed = source
        elif case < 3 or not affine:
            profile, _ = known_offsets(*source.shape[-2:], float(rng.uniform(.012, .075)),
                                       f"rf21-train:{rng.integers(2**62)}")
            row, column = (value.to(source) for value in profile)
            observed = source + row[None, :, None] + column[None, None, :]
        else:
            slope, offset = (rng.normal(0, rng.uniform(.02, .08), source.shape[-1]) for _ in range(2))
            gain = torch.as_tensor(slope, device=source.device, dtype=source.dtype)
            bias = torch.as_tensor(offset, device=source.device, dtype=source.dtype)
            observed = ((source * (1 + gain) + bias).clamp(0, 1) * 255).floor() / 255
        images.append(observed)
        dirty.append(case != 0)
    return torch.stack(images), torch.tensor(dirty, dtype=torch.bool, device=clean.device)


def fit(run, cfg, model, reference_args, training, radiometry, provenance):
    fit_log = run / "training.jsonl"
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.stages.parameters(), "lr": cfg["encoder_lr"]},
        {"params": [parameter for name, parameter in model.named_parameters()
                    if not name.startswith("backbone.stages.")], "lr": cfg["learning_rate"]},
    ], weight_decay=.01)
    resume = run / "weights" / "resume.pt"
    step0 = 0
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["provenance"] != provenance:
            raise ValueError("Cannot resume with changed protocol, weights, or source code.")
        model.load_state_dict(saved["candidate"])
        optimizer.load_state_dict(saved["optimizer"])
        step0 = saved["step"]
    model.train()
    fallback = reference_args[:3]
    for step in range(step0 + 1, cfg["steps"] + 1):
        dataset = (*DATASETS, None)[(step - 1) % 4]
        rng = np.random.default_rng(cfg["seed"] * 100003 + step)
        torch.manual_seed(cfg["seed"] * 100003 + step)
        if dataset is None:
            clean = crop_restoration(radiometry, rng, cfg["batch"], cfg["patch"])
        else:
            clean, target = crop_rows(training[dataset], rng, cfg["batch"], cfg["patch"])
        raw, dirty = augment(clean, rng, affine=dataset is None)
        prior = propose(raw, *fallback)
        restored, candidate, decision, gain = model.correct(raw, prior)
        axis_c, axis_r = axis_terms(candidate - clean)
        error = (candidate - clean) * 255
        weighted = F.smooth_l1_loss(error, torch.zeros_like(error), beta=3)
        axis = 255 * (axis_c.abs().mean() + axis_r.abs().mean())
        edge = 255 * ((candidate.diff(dim=-1) - clean.diff(dim=-1)).abs().mean()
                      + (candidate.diff(dim=-2) - clean.diff(dim=-2)).abs().mean()) / 2
        dims = (-3, -2, -1)
        observed_risk = (raw - clean).square().mean(dims)
        proposed_risk = (prior - clean).square().mean(dims)
        projected_risk = (projection(raw).clamp(0, 1) - clean).square().mean(dims)
        label = (dirty & ((observed_risk - torch.minimum(proposed_risk, projected_risk)) >
                         (0.25 / 255) ** 2)).float()
        gate_loss = F.binary_cross_entropy_with_logits(decision.flatten(), label)
        reconstruction = (weighted + .35 * axis + .2 * edge) / 8
        if dataset is None:
            semantic = reconstruction.new_zeros(())
        else:
            joint_input = restored if cfg["semantic_gradient"] else restored.detach()
            with precision():
                logits = model.segment(joint_input, dataset)
            losses = F.cross_entropy(logits, target, ignore_index=255, reduction="none")
            semantic = losses.sum() / (target != 255).sum().clamp_min(1)
        loss = semantic + cfg["radiometry_weight"] * reconstruction + cfg["gate_weight"] * gate_loss
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError(f"Nonfinite training objective at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % cfg["log_every"] == 0 or step == cfg["steps"]:
            entry = {"step": step, "dataset": dataset, "loss": float(loss.detach()),
                     "segmentation_ce": float(semantic.detach()), "radiometry": float(reconstruction.detach()),
                     "gate_bce": float(gate_loss.detach()), "mean_spatial_residual_weight": float(gain.detach().mean()),
                     "peak_memory_bytes": int(torch.cuda.max_memory_allocated())}
            print(entry, flush=True)
            with fit_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            state(run, "training", step=step, total=cfg["steps"])
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            payload = {"step": step, "candidate": model.state_dict(), "provenance": provenance}
            save_checkpoint({**payload, "optimizer": optimizer.state_dict()}, resume)
            save_checkpoint(payload, checkpoint_path(run, step))


def common_segmenter(dataset, classes):
    folder = COMPARISON / "jobs" / f"segformer_b0-{dataset}"
    selected = load(folder / "selected.json")
    weight = folder / "selected.pt"
    if digest(weight) != selected["sha256"]:
        raise ValueError(f"Frozen common SegFormer weights changed for {dataset}.")
    segmenter = make_segmentation("segformer_b0", COMPARISON / "assets", classes).to(DEVICE).eval()
    segmenter.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    return segmenter, selected["sha256"]


@torch.inference_mode()
def radiometric_bank(reference_args, seed):
    restorer, bias, option, development, _ = reference_args
    clean = load_development(development, "validation", DEVICE)
    rng = np.random.RandomState(seed)
    affine = torch.cat([generate_author_default(frame, rng)[0] for frame in clean.split(1)])
    additive, _ = augment(clean, np.random.default_rng(seed), affine=False, condition=1)
    stress = {}
    for condition, raw in (("clean", clean), ("author_script", affine), ("additive_row_column", additive)):
        print(f"preparing restoration validation {condition} ({len(clean)} sources)", flush=True)
        prior = propose(raw, restorer, bias, option)
        biases = torch.cat([bias(x.clamp(0, 1))[0] for x in raw.split(1)])
        stress[condition] = (clean, raw, prior, biases)
    return stress


def quality_summary(rows):
    average = lambda key: float(np.mean([row[key] for row in rows]))
    metrics = {
        "frames": len(rows), "exact_input_frames": sum(row["exact_input"] for row in rows),
        "accepted_frames": sum(row["accepted"] for row in rows),
        "mean_ssim": float(np.mean([row["author_scores"]["ssim"] for row in rows])),
    }
    psnr = [row["author_scores"]["psnr"] for row in rows]
    metrics["mean_psnr_db"] = float(np.mean(psnr)) if all(value is not None for value in psnr) else None
    metrics["pooled_psnr_db"] = -10 * np.log10(average("mse")) if average("mse") else None
    for name in ("vertical_edge", "low_texture"):
        pixels = sum(row[name]["pixels"] for row in rows)
        metrics[f"{name}_worsened_fraction"] = (sum(row[name]["worsened_pixels"] for row in rows) /
                                                pixels if pixels else None)
    for name in ("axis_rmse_dn", "within_column_rmse_dn", "vertical_gradient_mae_dn"):
        metrics[name] = average(name)
    return metrics


@torch.inference_mode()
def restoration_validation(model, bank, calibration, threshold=None):
    model.eval()
    clean, raw, prior, _ = bank["clean"]
    probabilities = torch.cat([model.correct(x, p)[2].sigmoid().flatten()
                               for x, p in zip(raw.split(1), prior.split(1), strict=True)])
    if threshold is None:
        threshold = float(probabilities[:calibration].max())
    model.threshold.fill_(threshold)
    released = make_model("ascnet", COMPARISON / "assets").to(DEVICE).eval()
    kernel = window(DEVICE)
    results = {}
    for condition, (clean, raw, prior, biases) in bank.items():
        print(f"scoring restoration validation {condition}", flush=True)
        split = [value[calibration:].split(1) for value in (clean, raw, prior, biases)]
        groups = defaultdict(list)
        for index, (truth, observed, base, bias) in enumerate(zip(*split, strict=True), calibration):
            restored, candidate, evidence, _ = model.correct(observed, base)
            accepted = bool(evidence.sigmoid().item() > threshold)
            proj = projection(observed)
            oracle = proj + truth - projection(truth)
            height, width = observed.shape[-2:]
            padded = F.pad(observed.clamp(0, 1), (0, (-width) % 16, 0, (-height) % 16), mode="replicate")
            ascnet = released(padded)[..., :height, :width]
            modes = {"raw": observed, "projection": proj, "rf19": base, "ascnet": ascnet,
                     "unified": restored, "ungated": candidate, "oracle_axis": oracle}
            masks = reference_masks(truth)
            for name, prediction in modes.items():
                if not bool(torch.isfinite(prediction).all()):
                    raise FloatingPointError(f"Nonfinite restoration {condition}/{name}.")
                exact = torch.equal(prediction, observed)
                error = prediction.clamp(0, 1) - truth
                enabled = (prediction - observed).abs().amax(-2, keepdim=True) > 0
                row = statistics(truth, prediction, bias, masks, enabled, kernel)
                component = radiometric_components(prediction.clamp(0, 1), truth, spectrum=True)
                axis_rmse = float(error.mean(-2).square().mean().sqrt() * 255)
                within = float((error - error.mean(-2, keepdim=True)).square().mean().sqrt() * 255)
                row.update(component, source_position=index, exact_input=exact,
                           accepted=accepted if name == "unified" else not exact,
                           evidence=float(evidence.sigmoid().item()), mse=float(error.square().mean()),
                           axis_rmse_dn=axis_rmse, within_column_rmse_dn=within,
                           vertical_gradient_mae_dn=float(error.diff(dim=-2).abs().mean() * 255))
                groups[name].append(row)
        results[condition] = {name: {"summary": quality_summary(rows), "rows": rows}
                              for name, rows in groups.items()}
    return {"threshold": threshold, "calibration_count": calibration,
            "clean_calibration_scores": probabilities[:calibration].tolist(), "conditions": results}


def add_segmentation(metric, logits, target):
    prediction = logits.argmax(dim=1, keepdim=True).cpu()
    metric.add({"label": prediction, "logits": logits.cpu(),
                "stable": torch.zeros_like(prediction, dtype=torch.bool), "slopes": None, "margin": None},
               target[None], 255, False, selection=True)


@torch.inference_mode()
def segmentation_validation(model, reference_args, validation, counts):
    model.eval()
    fallback = reference_args[:3]
    result = {}
    for dataset, rows in validation.items():
        print(f"scoring segmentation and frozen cascade {dataset} ({len(rows)} sources)", flush=True)
        frozen_model, sha = common_segmenter(dataset, counts[dataset])
        results = {}
        for condition in CONDITIONS:
            modes = ("raw", "projection", "projection_clipped", "rf19", "unified", "oracle_axis")
            metrics = {head: {name: SegmentationMetrics(counts[dataset]) for name in modes}
                       for head in ("unified_head", "frozen_cascade")}
            accepted, clipped_pixels, pixels = 0, 0, 0
            for row in rows:
                clean = row["image"][None].to(DEVICE, torch.float32)
                raw = clean
                if condition != "observed":
                    (r, c), _ = known_offsets(*clean.shape[-2:], float(condition),
                                               f'paper-comparison:{row["id"]}')
                    raw = clean + (r[:, None] + c[None, :]).to(clean)
                prior = propose(raw, *fallback)
                restored, _, evidence, _ = model.correct(raw, prior)
                accepted += int(evidence.sigmoid().item() > model.threshold.item())
                proj = projection(raw)
                clipped_pixels += int(((raw < 0) | (raw > 1)).sum())
                pixels += raw.numel()
                variants = torch.cat((raw, proj, projection(raw.clamp(0, 1)), prior,
                                      restored, proj + clean - projection(clean)))
                with precision():
                    branch = model.segment(variants, dataset)
                    cascade = frozen_model(variants)
                for index, name in enumerate(modes):
                    add_segmentation(metrics["unified_head"][name], branch[index:index + 1], row["label"])
                    add_segmentation(metrics["frozen_cascade"][name], cascade[index:index + 1], row["label"])
            results[condition] = {head: {name: metric.result() for name, metric in values.items()}
                                  for head, values in metrics.items()}
            results[condition]["accepted"] = accepted
            results[condition]["clipped_pixel_fraction"] = clipped_pixels / pixels
            print(f"{dataset} {condition} candidate mIoU "
                  f"{results[condition]['unified_head']['unified']['miou']:.4f}; "
                  f"frozen cascade {results[condition]['frozen_cascade']['unified']['miou']:.4f}", flush=True)
        result[dataset] = {"sources": [row["id"] for row in rows], "frozen_segmenter_sha256": sha,
                           "conditions": results}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    started = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg_sha = digest(run / "config.json")
    if (run / "summary.json").is_file():
        summary = load(run / "summary.json")
        if (summary["provenance"]["configuration_sha256"] != cfg_sha or
                digest(run / "weights" / "unified.pt") != summary["checkpoint_sha256"]):
            raise ValueError("Existing completed run failed its integrity check.")
        state(run, "complete", step=cfg["steps"], kind="development")
        return
    state(run, "starting", step=0, total=cfg["steps"])
    print("Verifying RF19 and public split assets.", flush=True)
    reference_args = reference(DEVICE)
    provenance = {
        "configuration_sha256": cfg_sha,
        "rf19_sha256": digest(RF19 / "rounds/r05/weights/mean.pt"),
        "bias_sha256": reference_args[4]["bias_sha256"],
        "development_sha256": reference_args[4]["development_sha256"],
        "encoder_sha256": digest(ENCODER),
        "model_source_sha256": digest(Path(__file__).with_name("unified_radflow.py")),
        "study_source_sha256": digest(Path(__file__)),
    }
    training, validation, counts, splits = {}, {}, {}, {}
    for index, dataset in enumerate(DATASETS):
        manifest, training[dataset] = rows_for(dataset, "train")
        _, val = rows_for(dataset, "val")
        validation[dataset] = choose_rows(val, cfg["semantic_validation_frames"], cfg["validation_seed"] + index)
        counts[dataset] = manifest.classes
        train_ids, val_ids = [{row["id"] for row in values} for values in (training[dataset], val)]
        if train_ids & val_ids or len(train_ids) != len(training[dataset]) or len(val_ids) != len(val):
            raise ValueError(f"Development split is not disjoint or has duplicated IDs: {dataset}")
        splits[dataset] = {"classes": counts[dataset], "training": len(training[dataset]), "validation": len(val),
                           "diagnostic_ids": [row["id"] for row in validation[dataset]],
                           "official_manifest_source": str(split_manifest(dataset, "test").path)}
    save(run / "splits.json", splits)
    radiometry = load_development(reference_args[3], "train", DEVICE)
    print(f"Loaded {[(key, len(value)) for key, value in training.items()]} and {len(radiometry)} restoration sources.", flush=True)
    model = UnifiedRadFlow(counts, ENCODER).to(DEVICE)
    fit(run, cfg, model, reference_args, training, radiometry, provenance)
    state(run, "validating_restoration", step=cfg["steps"])
    bank = radiometric_bank(reference_args, cfg["validation_seed"])
    restoration = restoration_validation(model, bank, cfg["calibration_frames"])
    save(run / "restoration-development.json", restoration)
    state(run, "validating_semantics", step=cfg["steps"])
    semantics = segmentation_validation(model, reference_args, validation, counts)
    save(run / "segmentation-development.json", semantics)
    bundle = run / "weights" / "unified.pt"
    save_checkpoint({"candidate": model.state_dict(), "proposal": reference_args[0].state_dict(),
                     "bias": reference_args[1].state_dict(), "rf19_option": reference_args[2],
                     "provenance": provenance, "class_counts": counts, "step": cfg["steps"]}, bundle)
    save(run / "summary.json", {"status": "complete", "stage": "development_only", "provenance": provenance,
                               "checkpoint_sha256": digest(bundle), "elapsed_seconds": time.perf_counter() - started,
                               "radiometry": {condition: {name: values["summary"] for name, values in methods.items()}
                                              for condition, methods in restoration["conditions"].items()},
                               "semantic_conditions": semantics})
    state(run, "complete", step=cfg["steps"], kind="development")
    print(f"Development evaluation complete. Unified checkpoint SHA-256 {digest(bundle)}.", flush=True)


if __name__ == "__main__":
    main()
