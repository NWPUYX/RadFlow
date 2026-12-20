"""Train the shared label encoder with the exact frozen RadFlow correction output."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .class_sampling import ClassUniformCrops
from .column_correction import digest
from .comparison_runtime import precision
from .data import known_offsets
from .metrics import SegmentationMetrics
from .run import save_checkpoint
from .semantic_prototypes import matched_prototype_loss
from .shared_thermal_encoder import MIT_B5, ThermalMiTB5, replace_semantic_encoder
from .study import load, save
from .thermal_teacher import affinity_loss, frozen_teacher, teacher_provenance
from .unified_inference import load_unified
from .unified_study import COMPARISON, DATASETS, add_segmentation, augment, crop_rows, choose_rows, rows_for, state


def semantic_key(key):
    return key.startswith(("backbone.", "heads."))


def paired_batch(clean, rng):
    groups = clean.tensor_split(4)
    additive, _ = augment(groups[2], rng, affine=False, condition=1)
    affine, _ = augment(groups[3], rng, affine=True, condition=3)
    return torch.cat((*groups[:2], additive, affine))


def aligned_batch(clean, rng):
    first, second = clean.chunk(2)
    additive, _ = augment(first, rng, affine=False, condition=1)
    additive[::2] = torch.lerp(first[::2], additive[::2], .5)
    affine, _ = augment(second, rng, affine=True, condition=3)
    return torch.cat((clean, additive.clamp(0, 1), affine))


def aligned_consistency(logits, target, stride, step):
    """Teach only from correct clean pixels, without a gradient into the target."""
    y, x = divmod((step - 1) % (stride ** 2), stride)
    clean, noisy = logits[:, :, y::stride, x::stride].chunk(2)
    truth = target[:len(clean), y::stride, x::stride]
    teacher = clean.detach().float().softmax(dim=1)
    use = (teacher.argmax(dim=1) == truth) & (truth != 255)
    divergence = F.kl_div(noisy.float().log_softmax(dim=1), teacher, reduction="none").sum(dim=1)
    return (divergence * use).sum() / use.sum().clamp_min(1)


def lovasz_present(logits, labels, stride, step):
    """Estimate the mean class-specific IoU surrogate on a rotating pixel grid."""
    y, x = divmod((step - 1) % (stride ** 2), stride)
    sample = logits[..., y::stride, x::stride]
    target = labels[..., y::stride, x::stride].reshape(-1)
    valid = target != 255
    target = target[valid]
    if not target.numel():
        return sample.sum() * 0
    probabilities = sample.float().softmax(dim=1).movedim(1, -1).reshape(-1, logits.size(1))[valid]
    losses = []
    for index in target.unique().tolist():
        positives = target == index
        errors = (positives.float() - probabilities[:, index]).abs()
        sorted_errors, order = errors.sort(descending=True)
        ordered_labels = positives[order].float()
        total = ordered_labels.sum()
        intersection = total - ordered_labels.cumsum(0)
        union = total + (1 - ordered_labels).cumsum(0)
        jaccard = 1 - intersection / union
        increments = jaccard - F.pad(jaccard[:-1], (1, 0))
        losses.append(torch.dot(sorted_errors, increments))
    return torch.stack(losses).mean()


@torch.inference_mode()
def validation(pipeline, panels, conditions=("observed", "0.06"), clip=False):
    pipeline.eval()
    report = {}
    for name, (classes, rows) in panels.items():
        report[name] = {}
        for condition in conditions:
            metric = SegmentationMetrics(classes)
            for row in rows:
                image = row["image"][None].cuda().float()
                if condition != "observed":
                    (r, c), _ = known_offsets(*image.shape[-2:], float(condition), f'paper-comparison:{row["id"]}')
                    image = image + (r[:, None] + c[None, :]).to(image)
                    if clip:
                        image = image.clamp(0, 1)
                with precision():
                    logits = pipeline(image, name)[1]
                add_segmentation(metric, logits, row["label"])
            report[name][condition] = metric.result()["miou"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    prior_report = load(parent / "summary.json")
    spectral = run.parent / cfg["spectral_evidence"] / "summary.json"
    probe = load(spectral)
    spectral_parents = (prior_report["checkpoint_sha256"], prior_report["provenance"].get("parent_checkpoint_sha256"))
    inherited_recovery = prior_report["provenance"].get("spectral_evidence_sha256") == digest(spectral)
    if prior_report["status"] != "complete" or (probe["checkpoint_sha256"] not in spectral_parents
                                                 and not inherited_recovery):
        raise ValueError("The selected radiometry evidence differs from the frozen parent.")
    initial = parent / "weights" / "unified.pt"
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    provenance = {**prior_report["provenance"], "parent_checkpoint_sha256": prior_report["checkpoint_sha256"],
                  "spectral_evidence_sha256": digest(spectral),
                  "study_source_sha256": digest(Path(__file__)),
                  "axis_source_sha256": digest(Path(__file__).with_name("axis_frequency.py")),
                  "configuration_sha256": digest(run / "config.json")}
    semantic_architecture = cfg.get("semantic_architecture", "mit_b0")
    warm_start = cfg.get("warm_start_semantics", False)
    fraction = cfg.get("class_uniform_fraction", 0.)
    matched_sampling = "class_uniform_fraction" in cfg
    aligned = "consistency_weight" in cfg
    consistency_weight = cfg.get("consistency_weight", 0.)
    prototype_weight = cfg.get("prototype_weight", 0.)
    teacher_weight = cfg.get("thermal_teacher_weight", 0.)
    micro_batch = cfg.get("micro_batch", cfg["batch"])
    if not 1 <= micro_batch <= cfg["batch"]:
        raise ValueError("Invalid semantic micro-batch size.")
    if aligned and (fraction or consistency_weight < 0 or cfg["batch"] % 4 or micro_batch != cfg["batch"]):
        raise ValueError("Aligned consistency requires a full batch of clean/additive/affine pairs.")
    if prototype_weight < 0 or (prototype_weight and not aligned):
        raise ValueError("Prototype training requires aligned clean and corrupted inputs.")
    if teacher_weight < 0 or (teacher_weight and not aligned):
        raise ValueError("Thermal teacher affinity requires aligned clean and corrupted inputs.")
    if teacher_weight:
        provenance.update(teacher_provenance(COMPARISON))
    if "prototype_weight" in cfg:
        provenance["semantic_prototypes_source_sha256"] = digest(Path(__file__).with_name("semantic_prototypes.py"))
    validation_conditions = cfg.get("validation_conditions", ("observed", "0.06"))
    validation_clip = cfg.get("validation_clip", False)
    if not 0 <= fraction <= 1:
        raise ValueError("Class-uniform sampling fraction must lie between zero and one.")
    if matched_sampling:
        provenance["class_sampling_sources"] = {
            name: digest(Path(__file__).with_name(name)) for name in ("class_sampling.py", "unified_study.py")
        }
        provenance["selection_exclusions"] = {
            name: digest(run / name) for name in cfg["validation_exclude"]
        }
    if semantic_architecture == "mit_b5":
        encoder_hash = digest(MIT_B5)
        if encoder_hash != load(COMPARISON / "config.json")["asset_sha256"]["mit-b5.bin"]:
            raise ValueError("Frozen ImageNet MiT-B5 initialization changed.")
        provenance.update(
            semantic_encoder_sha256=encoder_hash,
            semantic_architecture_source_sha256=digest(Path(__file__).with_name("shared_thermal_encoder.py")),
            semantic_blocks_source_sha256=digest(Path(__file__).with_name("segformer.py")),
        )
    elif semantic_architecture != "mit_b0":
        raise ValueError(f"Unknown semantic architecture: {semantic_architecture}")
    summary_path = run / "summary.json"
    weight_path = run / "weights/unified.pt"
    if summary_path.is_file():
        summary = load(summary_path)
        if summary["provenance"] != provenance or digest(weight_path) != summary["checkpoint_sha256"]:
            raise ValueError("Existing RF25 outputs changed.")
        state(run, "complete", kind="semantic_development_only")
        return
    state(run, "starting", step=0, total=cfg["steps"])
    pipeline = load_unified(initial, prior_report["checkpoint_sha256"], "cuda")
    if matched_sampling:
        if pipeline.row.axis.base.spectral_sigma != cfg["spectral_sigma"]:
            raise ValueError("Semantic training must retain the frozen spectral setting.")
    else:
        pipeline.spectral_sigma = cfg["spectral_sigma"]
    model = pipeline.candidate
    teacher = frozen_teacher(COMPARISON) if teacher_weight else None
    classes = {}
    training, panels, splits = {}, {}, {}
    blocked_panels = [load(run / path) for path in cfg.get("validation_exclude", [])]
    for index, name in enumerate(DATASETS):
        manifest, training[name] = rows_for(name, "train")
        _, eligible = rows_for(name, "val")
        if {row["id"] for row in training[name]} & {row["id"] for row in eligible}:
            raise ValueError(f"Overlapping train and validation IDs for {name}.")
        blocked = {identifier for panel in blocked_panels for identifier in panel[name]["source_ids"]}
        available = [row for row in eligible if row["id"] not in blocked]
        rows = choose_rows(available, cfg["validation_frames"], cfg["validation_seed"] + index)
        if matched_sampling and len(rows) != cfg["validation_frames"]:
            raise ValueError(f"Insufficient unused checkpoint selection inputs for {name}.")
        classes[name] = manifest.classes
        panels[name] = (manifest.classes, rows)
        splits[name] = {"training": len(training[name]), "validation": [row["id"] for row in rows]}
    save(run / "splits.json", splits)
    samplers = {name: ClassUniformCrops(training[name], classes[name]) for name in DATASETS} if fraction else {}
    exposure = {name: torch.zeros(classes[name], device="cuda", dtype=torch.long) for name in DATASETS}
    if semantic_architecture == "mit_b5" and not warm_start:
        replace_semantic_encoder(model, classes, pretrained=True)
        pipeline.cuda()
    if warm_start and semantic_architecture == "mit_b5" and not isinstance(model.backbone, ThermalMiTB5):
        raise ValueError("The warm-start checkpoint must already contain the selected semantic encoder.")
    model.backbone.requires_grad_(True)
    model.heads.requires_grad_(True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW((
        {"params": model.backbone.stages.parameters(), "lr": cfg["encoder_lr"]},
        {"params": [*model.backbone.projections.parameters(), *model.backbone.fuse.parameters(),
                    *model.heads.parameters()], "lr": cfg["head_lr"]},
    ), weight_decay=.01)
    resume_path = run / "weights/resume.pt"
    best_path = run / "weights/best_semantic.pt"
    first = 0
    best = -1.
    if resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if saved["provenance"] != provenance:
            raise ValueError("RF25 resume inputs changed.")
        model.load_state_dict(saved["candidate"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        first, best = saved["step"], saved["best"]
        if matched_sampling:
            exposure = {name: counts.cuda() for name, counts in saved["sampled_class_pixels"].items()}
    elif warm_start:
        state(run, "validating_initial", step=0, total=cfg["steps"])
        scores = validation(pipeline, panels, validation_conditions, validation_clip)
        best = float(np.mean([value for group in scores.values() for value in group.values()]))
        save(run / "validation" / "step-000000.json", {"step": 0, "criteria": best, "miou": scores})
        save_checkpoint({"candidate": model.state_dict(), "step": 0, "validation": scores}, best_path)
    log = run / "training.jsonl"
    lovasz_weight = cfg.get("lovasz_weight", 0.)
    lovasz_stride = cfg.get("lovasz_stride", 4)
    if lovasz_weight < 0 or not 1 <= lovasz_stride <= cfg["patch"]:
        raise ValueError("Invalid macro-IoU training objective.")
    schedule = DATASETS * 5 + ("soda", "fmb") * 2
    history = []
    for step in range(first + 1, cfg["steps"] + 1):
        dataset = schedule[(step - 1) % len(schedule)]
        seed = cfg["seed"] * 100003 + step
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        anchor_rng = np.random.default_rng([seed, 1]) if fraction else None
        anchors = samplers[dataset].anchors(cfg["batch"], fraction, anchor_rng) if fraction else None
        crop_count = cfg["batch"] // 2 if aligned else cfg["batch"]
        raw, labels = crop_rows(training[dataset], rng, crop_count, cfg["patch"],
                                anchors=anchors, anchor_rng=anchor_rng)
        degradation_rng = np.random.default_rng([seed, 2]) if matched_sampling or aligned else rng
        if aligned:
            observed = aligned_batch(raw, degradation_rng)
            labels = torch.cat((labels, labels))
        else:
            observed = paired_batch(raw, degradation_rng)
        if matched_sampling:
            y, x = divmod((step - 1) % (lovasz_stride ** 2), lovasz_stride)
            labels_on_grid = labels[:, y::lovasz_stride, x::lovasz_stride].reshape(-1)
            exposure[dataset] += torch.bincount(labels_on_grid, minlength=256)[:classes[dataset]]
        model.backbone.train()
        model.heads.train()
        optimizer.zero_grad(set_to_none=True)
        valid_count = (labels != 255).sum().clamp_min(1)
        total_ce, total_lovasz, total_consistency, total_prototype, total_teacher = 0., 0., 0., 0., 0.
        for view, target in zip(observed.split(micro_batch), labels.split(micro_batch), strict=True):
            with torch.no_grad():
                corrected = pipeline(view)
                if teacher is not None:
                    with precision():
                        clean_tokens = teacher(raw)
            features = []
            hook = (model.heads[dataset].register_forward_pre_hook(lambda _, inputs: features.append(inputs[0]))
                    if prototype_weight or teacher_weight else None)
            try:
                with precision():
                    logits = model.segment(corrected, dataset)
            finally:
                if hook is not None:
                    hook.remove()
            ce = F.cross_entropy(logits, target, ignore_index=255, reduction="sum") / valid_count
            loss = ce
            if lovasz_weight:
                macro_loss = lovasz_present(logits, target, lovasz_stride, step)
                macro_loss = macro_loss * (target != 255).sum() / valid_count
                loss = ce + lovasz_weight * macro_loss
                total_lovasz += float(macro_loss.detach())
            if consistency_weight:
                consistent = aligned_consistency(logits, target, lovasz_stride, step)
                loss = loss + consistency_weight * consistent
                total_consistency += float(consistent.detach())
            if prototype_weight:
                prototype = matched_prototype_loss(features[0], target, classes[dataset], step)
                loss = loss + prototype_weight * prototype
                total_prototype += float(prototype.detach())
            if teacher_weight:
                affinity = affinity_loss(features[0], clean_tokens, target, classes[dataset], teacher.patch, step)
                loss = loss + teacher_weight * affinity
                total_teacher += float(affinity.detach())
            features.clear()
            loss.backward()
            total_ce += float(ce.detach())
        nn.utils.clip_grad_norm_(parameters, 2.0, error_if_nonfinite=True)
        optimizer.step()
        history.append((total_ce, total_lovasz, total_consistency, total_prototype, total_teacher))
        if step == 1 or step % cfg["log_every"] == 0:
            average_ce, average_lovasz, average_consistency, average_prototype, average_teacher = np.mean(history, axis=0)
            entry = {"step": step, "dataset": dataset, "mean_semantic_ce": float(average_ce),
                     "mean_lovasz": float(average_lovasz),
                     "peak_memory_bytes": torch.cuda.max_memory_allocated()}
            if aligned:
                entry["mean_consistency"] = float(average_consistency)
            if "prototype_weight" in cfg:
                entry["mean_prototype"] = float(average_prototype)
            if "thermal_teacher_weight" in cfg:
                entry["mean_thermal_affinity"] = float(average_teacher)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(entry, flush=True)
            state(run, "training", step=step, total=cfg["steps"])
            history.clear()
        should_validate = step % cfg["evaluate_every"] == 0 or step == cfg["steps"]
        if should_validate:
            optimizer.zero_grad(set_to_none=True)
            del corrected, logits, loss, ce
            if lovasz_weight:
                del macro_loss
            if consistency_weight:
                del consistent
            if prototype_weight:
                del prototype
            if teacher_weight:
                del affinity, clean_tokens
            torch.cuda.empty_cache()
            state(run, "validating", step=step, total=cfg["steps"])
            scores = validation(pipeline, panels, validation_conditions, validation_clip)
            torch.cuda.empty_cache()
            selection_score = float(np.mean([value for group in scores.values() for value in group.values()]))
            save(run / "validation" / f"step-{step:06}.json", {"step": step, "criteria": selection_score, "miou": scores})
            if selection_score > best:
                best = selection_score
                save_checkpoint({"candidate": model.state_dict(), "step": step, "validation": scores}, best_path)
        if step % cfg["save_every"] == 0 or should_validate:
            snapshot = {"candidate": model.state_dict(), "step": step, "best": best,
                        "optimizer": optimizer.state_dict(), "provenance": provenance}
            if matched_sampling:
                snapshot["sampled_class_pixels"] = {name: counts.cpu() for name, counts in exposure.items()}
            save_checkpoint(snapshot, resume_path)
    best_semantics = torch.load(best_path, map_location="cpu", weights_only=True)
    frozen_bundle = torch.load(initial, map_location="cpu", weights_only=True)
    for name, param in frozen_bundle["candidate"].items():
        if not semantic_key(name) and not torch.equal(param, best_semantics["candidate"][name]):
            raise ValueError(f"Semantic training changed frozen radiometry parameter {name}.")
    save_checkpoint({**frozen_bundle, "candidate": best_semantics["candidate"], "step": best_semantics["step"],
                     "provenance": provenance, "spectral_sigma": cfg["spectral_sigma"],
                     "semantic_architecture": semantic_architecture}, weight_path)
    summary = {"status": "complete", "stage": "semantic_development_only",
               "checkpoint_sha256": digest(weight_path), "provenance": provenance,
               "semantic_validation": best_semantics["validation"], "step": best_semantics["step"],
               "unchanged_restoration_and_frozen_cascade_source": str(parent if matched_sampling else spectral)}
    if matched_sampling:
        summary["sampled_class_pixels"] = {name: counts.tolist() for name, counts in exposure.items()}
    save(summary_path, summary)
    state(run, "complete", step=cfg["steps"], kind="semantic_development_only")


if __name__ == "__main__":
    main()
