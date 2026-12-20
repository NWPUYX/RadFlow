"""Vary semantic training field of view while keeping the supervised pixels fixed."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .additive_evidence_study import comparison_panels
from .column_correction import digest
from .comparison_runtime import precision
from .data import known_offsets
from .native_thermal_alignment import aligned_feature_loss, native_student_features
from .run import save_checkpoint
from .semantic_domain_adapter import attach_semantic_adapters, remove_adapter_state
from .semantic_interpolation_study import verified_checkpoint, verify_pair
from .semantic_label_overlap import overlap_lookup, overlap_loss
from .semantic_local_contrast import STATE_KEY, attach_local_contrast
from .semantic_margin_study import CONDITIONS, validation_panels
from .semantic_margin_retention import repair_loss, retention_loss
from .semantic_region_loss import region_weights, weighted_clean_ce
from .semantic_sampling_review import score
from .semantic_source_coverage import training_source_schedule
from .soda_block_sampling import SodaBlockAnchors
from .study import load, save
from .thermal_teacher import frozen_teacher, teacher_provenance
from .unified_inference import load_unified
from .unified_risk_study import compare_strong
from .unified_semantic_study import aligned_batch, lovasz_present, validation
from .unified_study import COMPARISON, DATASETS, rows_for, state
from .weak_additive_study import additional_views


def matched_views(training, seed, batch, patch, samplers=None, region_support=False, planned_indices=None):
    rng = np.random.default_rng(seed)
    group_id = int(rng.integers(len(training)))
    group = training[group_id]
    indices = rng.integers(len(group), size=batch // 2)
    if planned_indices is not None:
        indices[:] = planned_indices
    anchors = samplers[group_id].choose(len(indices), seed) if samplers is not None else {}
    for slot, (index, _, _, _) in anchors.items():
        indices[slot] = index
    source = [group[i] for i in indices]
    images, labels, windows, regions = [], [], [], []
    height, width = source[0]["image"].shape[-2:]
    for slot, row in enumerate(source):
        img, label = row["image"], row["label"]
        mirrored = rng.random() < .5
        if mirrored:
            img, label = img.flip(-1), label.flip(-1)
        if region_support:
            regions.append(region_weights(label))
        images.append(img)
        labels.append(label)
        y = int(rng.integers(max(0, height - patch) + 1))
        x = int(rng.integers(max(0, width - patch) + 1))
        if slot in anchors:
            _, row_y, row_x, _ = anchors[slot]
            if mirrored:
                row_x = width - 1 - row_x
            y = min(max(y, row_y - patch + 1), row_y)
            x = min(max(x, row_x - patch + 1), row_x)
        windows.append((y, x))
    truth = torch.stack(images).cuda().float()
    target = torch.stack(labels).cuda()
    raw = aligned_batch(truth, np.random.default_rng([seed, 2]))
    padding = (0, max(0, patch - width), 0, max(0, patch - height))
    supervision = crop(F.pad(torch.cat((target, target)), padding, value=255), windows * 2, patch)
    if region_support:
        weights = crop(F.pad(torch.stack(regions).cuda(), padding), windows, patch)
        return raw, supervision, windows * 2, padding, weights
    return raw, supervision, windows * 2, padding


def crop(data, windows, patch):
    return torch.stack([value[..., y:y + patch, x:x + patch] for value, (y, x) in zip(data, windows, strict=True)])


def thermal_response(image, strength):
    """Apply a monotone response with linear tails to avoid clipping valid residuals."""
    center = image.clamp(0., 1.)
    curvature = center * (1. - center) + (image - center) * (1. - 2. * center)
    return image + strength * curvature


def matched_thermal_response(images, seed, amplitude):
    pairs = len(images) // 2
    rng = np.random.default_rng([seed, 81])
    strengths = np.zeros(pairs, dtype=np.float32)
    chosen = rng.choice(pairs, size=pairs // 2, replace=False)
    strengths[chosen] = rng.uniform(-amplitude, amplitude, size=len(chosen))
    strengths = torch.as_tensor(strengths, device=images.device).repeat(2).view(-1, 1, 1, 1)
    return thermal_response(images, strengths)


def supervised_logits(model, corrected, dataset, windows, padding, patch, native, with_features=False):
    with precision():
        if with_features:
            logits, dense = native_student_features(model, corrected, dataset)
        elif native:
            logits = model.segment(corrected, dataset)
        else:
            inputs = crop(F.pad(corrected, padding, mode="replicate"), windows, patch)
            return model.segment(inputs, dataset)
    cropped = crop(F.pad(logits, padding), windows, patch)
    return (cropped, dense) if with_features else cropped


def hard_macro_loss(logits, labels, step, stride=4):
    y, x = divmod((step - 1) % (stride ** 2), stride)
    target = labels[:, y::stride, x::stride]
    prediction = logits[..., y::stride, x::stride].float()
    cost = F.cross_entropy(prediction, target, ignore_index=255, reduction="none")
    valid = target != 255
    weight = -torch.expm1(-cost.detach()) * valid
    count = prediction.size(1)
    labels_safe = target.clamp(0, count - 1).flatten()
    totals = cost.new_zeros(count).scatter_add_(0, labels_safe, (cost * weight).flatten())
    mass = cost.new_zeros(count).scatter_add_(0, labels_safe, weight.flatten())
    supported = mass > 0
    return (totals / mass.clamp_min(8)).sum() / supported.sum().clamp_min(1)


def absent_class_margin_loss(logits, labels, step, stride=4, top_pixels=8):
    """Suppress competitive absent classes using the complete annotated window."""
    classes = logits.size(1)
    full = labels.flatten(1)
    annotated = full != 255
    counts = labels.new_zeros((len(labels), classes)).scatter_add_(
        1, full.masked_fill(~annotated, 0), annotated.to(labels.dtype))
    absent = (counts == 0) & annotated.any(dim=1, keepdim=True)
    y, x = divmod((step - 1) % (stride ** 2), stride)
    scores = logits[..., y::stride, x::stride].float().flatten(2)
    if not scores.size(-1):
        return scores.sum()
    truth = labels[:, y::stride, x::stride].flatten(1)
    valid = truth != 255
    reference = scores.gather(1, truth.masked_fill(~valid, 0).unsqueeze(1))
    margins = (scores - reference).clamp_min(0).masked_fill(~valid.unsqueeze(1), 0)
    hardest = margins.topk(min(top_pixels, margins.size(-1)), dim=-1).values.mean(dim=-1)
    return (hardest * absent).sum() / absent.sum().clamp_min(1)


def semantic_optimizer(model, cfg):
    if "semantic_adapter_scoped" in cfg:
        scoped = cfg["semantic_adapter_scoped"]
        if type(scoped) is not bool:
            raise ValueError("semantic_adapter_scoped must be true or false.")
        model.requires_grad_(False)
        attach_semantic_adapters(model, scoped)
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["head_lr"], weight_decay=.01)
    if cfg.get("train_local_contrast", False):
        model.requires_grad_(False)
        weight = attach_local_contrast(model)
        return torch.optim.AdamW([weight], lr=cfg["head_lr"], weight_decay=.01)
    head_only = cfg.get("freeze_shared_backbone", False)
    if type(head_only) is not bool:
        raise ValueError("freeze_shared_backbone must be true or false.")
    model.backbone.requires_grad_(not head_only)
    model.heads.requires_grad_(True)
    groups = [{"params": model.heads.parameters(), "lr": cfg["head_lr"]}]
    if not head_only:
        groups = [
            {"params": model.backbone.stages.parameters(), "lr": cfg["encoder_lr"]},
            {"params": [*model.backbone.projections.parameters(), *model.backbone.fuse.parameters(),
                        *model.heads.parameters()], "lr": cfg["head_lr"]},
        ]
    return torch.optim.AdamW(groups, weight_decay=.01)


def domainwise_adam(optimizer):
    """Share parameters and learning rates while isolating Adam history by domain."""
    return {
        name: torch.optim.AdamW([{**group, "params": list(group["params"])} for group in optimizer.param_groups])
        for name in DATASETS
    }


def train(run):
    cfg = load(run / "config.json")
    if cfg["batch"] % 4 or cfg["batch"] % cfg["micro"]:
        raise ValueError("Use paired effective and evenly split microbatches.")
    state(run, "loading_native_context_arms")
    parent, path, bundle = verified_checkpoint((run / cfg["parent"]).resolve())
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(path, parent["checkpoint_sha256"], "cuda")
    model = pipeline.candidate
    optimizer = semantic_optimizer(model, cfg)
    parameters = [par for par in model.parameters() if par.requires_grad]
    alignment_weight = cfg.get("native_teacher_weight", 0.)
    overlap_weight = cfg.get("cross_domain_overlap_weight", 0.)
    aligned_forward = "native_teacher_weight" in cfg or overlap_weight > 0
    if not 0. <= overlap_weight <= 1. or (overlap_weight and not cfg["native_context"]):
        raise ValueError("Cross-domain labels require native features and a bounded weight.")
    overlap = overlap_lookup(model, "cuda") if overlap_weight else {}
    response_amplitude = cfg.get("semantic_response_amplitude", 0.)
    if not 0. <= response_amplitude < 1.:
        raise ValueError("The thermal response amplitude must preserve strict monotonicity.")
    retention_weight = cfg.get("clean_margin_retention_weight", 0.)
    retention_class_balanced = cfg.get("class_balanced_retention", False)
    if not 0. <= retention_weight <= 1. or (retention_weight and not cfg["native_context"]):
        raise ValueError("Margin retention requires native features and a bounded weight.")
    if type(retention_class_balanced) is not bool or (retention_class_balanced and not retention_weight):
        raise ValueError("Class-balanced retention requires a nonzero clean margin objective.")
    repair_weight = cfg.get("clean_margin_repair_weight", 0.)
    if not 0. <= repair_weight <= 1. or (repair_weight and not retention_weight):
        raise ValueError("Margin repair requires a bounded weight and a frozen retention reference.")
    paired_repair = cfg.get("paired_margin_repair", False)
    if type(paired_repair) is not bool or (paired_repair and not repair_weight):
        raise ValueError("Paired margin repair requires the reference repair objective.")
    reference_model = deepcopy(model).eval().requires_grad_(False) if retention_weight else None
    teacher = projection = None
    if alignment_weight:
        if not cfg["native_context"] or not 0 < alignment_weight <= 1 or (cfg["batch"] // 2) % cfg["micro"]:
            raise ValueError("Native thermal alignment requires paired, native microbatches and a bounded weight.")
        teacher = frozen_teacher(COMPARISON)
        projection = nn.Conv2d(256, teacher.embed.out_channels, 1, bias=False).cuda()
        optimizer.add_param_group({"params": projection.parameters(), "lr": cfg["head_lr"]})
        parameters.extend(projection.parameters())
    scoped = cfg.get("domainwise_adam", False)
    if type(scoped) is not bool:
        raise ValueError("domainwise_adam must be true or false.")
    domain_optimizers = domainwise_adam(optimizer) if scoped else {}
    split_path = (run / cfg["selection_splits"]).resolve()
    selection = validation_panels(split_path)
    training, sampling = {}, {}
    for name, (_, selected) in selection.items():
        groups = defaultdict(list)
        manifest, rows = rows_for(name, "train")
        if {row["id"] for row in rows}.intersection(row["id"] for row in selected):
            raise ValueError(f"Native-context training overlaps checkpoint selection for {name}.")
        for row in rows:
            groups[tuple(row["image"].shape)].append(row)
        training[name] = list(groups.values())
        if name == "soda" and "soda_anchor_slots" in cfg:
            sampling[name] = [SodaBlockAnchors(group, manifest.classes, cfg["soda_anchor_slots"], cfg["soda_block_balance"])
                              for group in training[name]]
    provenance = {**bundle["provenance"], "parent_checkpoint_sha256": parent["checkpoint_sha256"],
                  "native_context_study_sha256": digest(Path(__file__)),
                  "native_context_cfg_sha256": digest(run / "config.json"),
                  "native_context_selection_sha256": digest(split_path)}
    if cfg.get("train_local_contrast", False):
        provenance["semantic_local_contrast_sha256"] = digest(Path(__file__).with_name("semantic_local_contrast.py"))
    if "semantic_adapter_scoped" in cfg:
        provenance["semantic_domain_adapter_sha256"] = digest(Path(__file__).with_name("semantic_domain_adapter.py"))
    if alignment_weight:
        provenance.update(teacher_provenance(COMPARISON))
        provenance["native_thermal_alignment_sha256"] = digest(Path(__file__).with_name("native_thermal_alignment.py"))
    if overlap:
        provenance["semantic_label_overlap_sha256"] = digest(Path(__file__).with_name("semantic_label_overlap.py"))
    if reference_model is not None:
        provenance["semantic_margin_retention_sha256"] = digest(Path(__file__).with_name("semantic_margin_retention.py"))
    if sampling:
        provenance["soda_block_sampling_sha256"] = digest(Path(__file__).with_name("soda_block_sampling.py"))
        provenance["class_uniform_sampling_sha256"] = digest(Path(__file__).with_name("class_sampling.py"))
    schedule = DATASETS * 5 + ("soda", "fmb") * 2
    use_coverage = cfg.get("source_coverage_sampling", False)
    if type(use_coverage) is not bool:
        raise ValueError("source_coverage_sampling must be true or false.")
    planned_sources = None
    if use_coverage:
        planned_sources, audit = training_source_schedule(training, sampling, schedule, cfg)
        source_record = run / "source-coverage.json"
        if source_record.is_file():
            if load(source_record) != audit:
                raise ValueError("The deterministic source-coverage plan changed.")
        else:
            save(source_record, audit)
        provenance["semantic_source_coverage_sha256"] = digest(Path(__file__).with_name("semantic_source_coverage.py"))
        provenance["semantic_source_exposure_sha256"] = digest(source_record)
    component_weight = cfg.get("clean_region_weight", 0.)
    if not 0 <= component_weight <= 1:
        raise ValueError("The clean-region loss weight must be between zero and one.")
    if "clean_region_weight" in cfg:
        provenance["semantic_region_loss_sha256"] = digest(Path(__file__).with_name("semantic_region_loss.py"))
    resume = run / "weights/resume.pt"
    selected_file = run / "weights/selected.pt"
    target = run / "weights/unified.pt"
    if (run / "summary.json").exists():
        existing = load(run / "summary.json")
        if existing["provenance"] != provenance or existing["checkpoint_sha256"] != digest(target):
            raise ValueError("Native-context outputs changed.")
        state(run, "complete", step=cfg["steps"], selected_step=existing["step"])
        return

    def select(step):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        state(run, "validating_native_context", step=step, total=cfg["steps"])
        conditions = cfg.get("validation_conditions", CONDITIONS)
        scores = validation(pipeline, selection, conditions=conditions, clip=cfg.get("validation_clip", True))
        if "validation_clean_weight" in cfg:
            clean_weight = cfg["validation_clean_weight"]
            raw = mean(domain["observed"] for domain in scores.values())
            corrupted = mean(value for domain in scores.values() for case, value in domain.items() if case != "observed")
            current = clean_weight * raw + (1 - clean_weight) * corrupted
        else:
            current = mean(value for domain in scores.values() for value in domain.values())
        save(run / "validation" / f"step-{step:06}.json", {"step": step, "criteria": current, "miou": scores})
        return current

    if resume.is_file():
        previous = torch.load(resume, map_location="cpu", weights_only=True)
        if previous["provenance"] != provenance:
            raise ValueError("Native context resume inputs changed.")
        model.load_state_dict(previous["candidate"], strict=True)
        if projection is not None:
            projection.load_state_dict(previous["teacher_projection"], strict=True)
        if domain_optimizers:
            states = previous["domain_optimizers"]
            if states.keys() != domain_optimizers.keys():
                raise ValueError("Optimizer checkpoint domains changed.")
            for domain, item in domain_optimizers.items():
                item.load_state_dict(states[domain])
        else:
            optimizer.load_state_dict(previous["optimizer"])
        start, best = previous["step"], previous["score"]
        del previous
    else:
        start, best = 0, select(0)
        save_checkpoint({"candidate": model.state_dict(), "step": start, "score": best}, selected_file)
    micro, patch = cfg["micro"], cfg["patch"]
    extra_weight = cfg.get("hard_macro_weight", 0.)
    if not 0 <= extra_weight <= 1:
        raise ValueError("The hard macro objective must have a weight between zero and one.")
    absent_weight = cfg.get("absent_class_margin_weight", 0.)
    if not 0 <= absent_weight <= 1.:
        raise ValueError("The absent class margin objective requires a bounded weight.")
    for step in range(start + 1, cfg["steps"] + 1):
        name = schedule[(step - 1) % len(schedule)]
        if domain_optimizers:
            optimizer = domain_optimizers[name]
        seed = cfg["seed"] * 100003 + step
        torch.manual_seed(seed)
        indices = planned_sources[step - 1] if planned_sources is not None else None
        views = matched_views(training[name], seed, cfg["batch"], patch, sampling.get(name), bool(component_weight),
                              indices)
        raw, labels, windows, padding = views[:4]
        weights = views[4] if component_weight else None
        clean_mass = weights.sum() if weights is not None else None
        with torch.no_grad():
            corrected = pipeline(raw)
            semantic_inputs = matched_thermal_response(corrected, seed, response_amplitude) if response_amplitude else corrected
            if teacher is not None:
                with precision():
                    teacher_features = torch.cat([teacher(chunk) for chunk in raw[:len(raw) // 2].split(2)])
        model.backbone.train()
        model.heads.train()
        for layer in model.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        optimizer.zero_grad(set_to_none=True)
        all_valid = (labels != 255).sum().clamp_min(1)
        ce_total, lovasz_total = corrected.new_zeros(()), corrected.new_zeros(())
        hard_total = corrected.new_zeros(())
        absent_total = corrected.new_zeros(()) if absent_weight else None
        region_total = corrected.new_zeros(())
        alignment_total = corrected.new_zeros(())
        overlap_total = corrected.new_zeros(())
        for part in range(0, len(labels), micro):
            stop = part + micro
            truth = labels[part:stop]
            output = supervised_logits(model, semantic_inputs[part:stop], name, windows[part:stop], padding, patch,
                                       cfg["native_context"], aligned_forward)
            out = output[0] if aligned_forward else output
            ce = F.cross_entropy(out, truth, ignore_index=255, reduction="sum") / all_valid
            valid = (truth != 255).sum()
            macro = lovasz_present(out, truth, 4, step) * valid / all_valid
            loss = ce + .35 * macro
            if overlap:
                def to_window(scores):
                    values = F.interpolate(scores.float(), size=raw.shape[-2:], mode="bilinear", align_corners=False)
                    return crop(F.pad(values, padding), windows[part:stop], patch)

                auxiliary = overlap_loss(model, output[1].float(), truth, overlap[name], to_window) * valid / all_valid
                overlap_total += auxiliary.detach()
                loss += overlap_weight * auxiliary
                del auxiliary
            if extra_weight:
                hard = hard_macro_loss(out, truth, step) * valid / all_valid
                hard_total += hard.detach()
                loss += extra_weight * hard
                del hard
            if absent_total is not None:
                absent = absent_class_margin_loss(out, truth, step) * (len(truth) / len(labels))
                absent_total += absent.detach()
                loss += absent_weight * absent
                del absent
            if weights is not None and part < len(weights):
                clean_count = min(stop, len(weights)) - part
                region = weighted_clean_ce(out[:clean_count], truth[:clean_count], weights[part:part + clean_count], clean_mass)
                region_total += region.detach()
                loss += component_weight * region
                del region
            if teacher is not None:
                pair = part % (len(raw) // 2)
                alignment = aligned_feature_loss(output[1], teacher_features[pair:pair + micro], truth,
                                                 windows[part:stop], raw.shape[-2:], teacher.patch, projection)
                alignment_total += alignment.detach() * valid / all_valid
                loss += alignment_weight * alignment * valid / all_valid
                del alignment
            loss.backward()
            ce_total += ce.detach()
            lovasz_total += macro.detach()
        retention = repair = None
        if reference_model is not None:
            model.backbone.eval()
            model.heads.eval()
            first = 2 * ((step - 1) % (len(raw) // 4))
            clean = slice(first, first + 2)
            with torch.no_grad():
                target_scores = supervised_logits(reference_model, corrected[clean], name, windows[clean],
                                                   padding, patch, True)
            current_scores = supervised_logits(model, corrected[clean], name, windows[clean], padding, patch, True)
            retention = retention_loss(current_scores, target_scores, labels[clean], retention_class_balanced)
            objective = retention_weight * retention
            if repair_weight:
                paired_scores = None
                if paired_repair:
                    offset = len(raw) // 2
                    paired = slice(first + offset, first + offset + 2)
                    paired_scores = supervised_logits(model, semantic_inputs[paired], name, windows[paired],
                                                      padding, patch, True)
                repair = repair_loss(current_scores, target_scores, labels[clean], paired_scores)
                objective = objective + repair_weight * repair
                del paired_scores
            objective.backward()
            del objective
            del current_scores, target_scores
        nn.utils.clip_grad_norm_(parameters, 2., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % cfg["log_every"] == 0:
            entry = {"step": step, "dataset": name, "source_shape": list(raw.shape[-2:]), "valid_pixels": int(all_valid),
                     "ce": float(ce_total), "lovasz": float(lovasz_total),
                     "peak_memory_bytes": torch.cuda.max_memory_allocated()}
            if "hard_macro_weight" in cfg:
                entry["hard_macro"] = float(hard_total)
            if absent_total is not None:
                entry["absent_class_margin"] = float(absent_total)
            if "clean_region_weight" in cfg:
                entry["clean_region_ce"] = float(region_total)
            if "native_teacher_weight" in cfg:
                entry["native_teacher_alignment"] = float(alignment_total)
            if overlap:
                entry["cross_domain_overlap"] = float(overlap_total)
            if retention is not None:
                entry["clean_margin_retention"] = float(retention.detach())
            if repair is not None:
                entry["clean_margin_repair"] = float(repair.detach())
            with (run / "training.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(entry, flush=True)
            state(run, "training_native_context", step=step, total=cfg["steps"])
        del out, output, ce, macro, loss, corrected, semantic_inputs, raw, views
        if teacher is not None:
            del teacher_features
        evaluate = step % cfg["evaluate_every"] == 0 or step == cfg["steps"]
        if evaluate:
            value = select(step)
            if value > best:
                best = value
                save_checkpoint({"candidate": model.state_dict(), "step": step, "score": best}, selected_file)
        if evaluate or step % cfg["save_every"] == 0:
            snapshot = {"candidate": model.state_dict(), "step": step, "score": best, "provenance": provenance}
            if domain_optimizers:
                snapshot["domain_optimizers"] = {domain: opt.state_dict() for domain, opt in domain_optimizers.items()}
            else:
                snapshot["optimizer"] = optimizer.state_dict()
            if projection is not None:
                snapshot["teacher_projection"] = projection.state_dict()
            save_checkpoint(snapshot, resume)
    picked = torch.load(selected_file, map_location="cpu", weights_only=True)
    contrast = picked["candidate"].pop(STATE_KEY) if cfg.get("train_local_contrast", False) else None
    adapters = None
    if "semantic_adapter_scoped" in cfg:
        scoped = cfg["semantic_adapter_scoped"]
        adapters = {"scoped": scoped, "tensors": remove_adapter_state(picked["candidate"], scoped, bundle["class_counts"])}
    result = {**bundle, "candidate": picked["candidate"], "step": picked["step"], "provenance": provenance}
    verify_pair(bundle, result)
    if contrast is not None or adapters is not None:
        for key, value in picked["candidate"].items():
            if not torch.equal(bundle["candidate"][key], value):
                raise RuntimeError(f"Frozen parent tensor changed: {key}")
    if contrast is not None:
        result["semantic_local_contrast"] = contrast
    if adapters is not None:
        result["semantic_domain_adapters"] = adapters
    if cfg.get("freeze_shared_backbone", False):
        for key, value in picked["candidate"].items():
            if key.startswith("backbone.") and not torch.equal(bundle["candidate"][key], value):
                raise RuntimeError(f"Frozen representation changed: {key}")
    save_checkpoint(result, target)
    save(run / "summary.json", {"status": "complete", "stage": "development_only", "checkpoint_sha256": digest(target),
                               "step": picked["step"], "score": picked["score"], "provenance": provenance})
    state(run, "complete", step=cfg["steps"], selected_step=picked["step"])


@torch.inference_mode()
def review(run):
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    arms = cfg.get("arms", ("crop", "native"))
    variable = cfg.get("comparison_field", "native_context")
    groups = {"frozen": parent, **{arm: run / arm for arm in arms}}
    if "archived_control" in cfg:
        groups[arms[0]] = run.parent / cfg["archived_control"]
    first_cfg, second_cfg = [load(groups[arm] / "config.json") for arm in arms]
    optional_controls = ("freeze_shared_backbone", "domainwise_adam", "cross_domain_overlap_weight",
                         "source_coverage_sampling", "clean_margin_retention_weight", "class_balanced_retention",
                         "absent_class_margin_weight", "clean_margin_repair_weight", "paired_margin_repair")
    default = False if variable in optional_controls else None
    if first_cfg.pop(variable, default) != 0 or not second_cfg.pop(variable) > 0 or first_cfg != second_cfg:
        raise ValueError(f"The matched models must vary only {variable}.")
    starts = [load(groups[arm] / "validation/step-000000.json") for arm in arms]
    if starts[0] != starts[1]:
        raise ValueError("The two arms initialized differently.")
    torch.backends.cuda.matmul.allow_tf32 = True
    base_report, _, bundle = verified_checkpoint(parent)
    reports, pipes = {}, {}
    for arm, folder in groups.items():
        summary, path, packed = verified_checkpoint(folder)
        if variable == "semantic_adapter_scoped" and arm != "frozen":
            adapter = packed.pop("semantic_domain_adapters")
            if adapter["scoped"] != load(folder / "config.json")[variable]:
                raise ValueError(f"The packed semantic adapter configuration differs in {arm}.")
            if any(not torch.equal(value, bundle["candidate"][name]) for name, value in packed["candidate"].items()):
                raise ValueError(f"The frozen semantic payload changed in {arm}.")
        verify_pair(bundle, packed)
        if arm != "frozen":
            source = packed["provenance"]
            if (source["parent_checkpoint_sha256"] != base_report["checkpoint_sha256"] or
                    source["native_context_cfg_sha256"] != digest(folder / "config.json")):
                raise ValueError(f"{arm} provenance differs from the matched experiment inputs.")
            if variable == "source_coverage_sampling" and arm == arms[1]:
                if source["semantic_source_exposure_sha256"] != digest(folder / "source-coverage.json"):
                    raise ValueError("The training source exposure evidence changed.")
        pipes[arm] = load_unified(path, summary["checkpoint_sha256"], "cuda")
        reports[arm] = {key: summary[key] for key in ("checkpoint_sha256", "score", "step") if key in summary}
    split = load((groups[arms[0]] / first_cfg["selection_splits"]).resolve())
    review_fixed_protocol(run, cfg, split, reports, pipes, base_report, parent)


def review_fixed_protocol(run, cfg, split, reports, pipes, base_report, parent):
    results = {}
    matched = load(run.parent / cfg["matched_protocol"] / "summary.json") if "matched_protocol" in cfg else None
    if matched is not None and matched["checkpoint_sha256"] != base_report["checkpoint_sha256"]:
        raise ValueError("The archived matched references use a different starting model.")
    strongest = {}
    conditions = tuple(load(COMPARISON / "config.json")["segmentation_conditions"]) if matched is not None else CONDITIONS

    def observed_recipe(clean, source, index):
        yield "observed", clean
        for condition in conditions:
            if condition != "observed":
                row, col = known_offsets(*clean.shape[-2:], float(condition), f"paper-comparison:{source}")[0]
                yield condition, clean + (row[:, None] + col[None, :]).to(clean)

    view_provider = observed_recipe if matched is not None else additional_views
    response_probe = cfg.get("response_probe")
    strengths = ()
    if response_probe is not None:
        value = response_probe["amplitude"]
        if not 0. < value < 1. or response_probe["panel"] not in cfg["thermal_panels"]:
            raise ValueError("The thermal response probe requires a predeclared panel and monotone strengths.")
        strengths = (-value, value)

    def response_views(clean, source, index):
        yield from view_provider(clean, source, index)
        for strength in strengths:
            yield f"response_{strength:+.2f}", thermal_response(clean, strength)

    for label, directory in cfg["thermal_panels"].items():
        panel = comparison_panels(run.parent / directory)
        strongest[label] = {}
        for name, (_, rows) in panel.items():
            if set(split[name]["validation"]).intersection(row["id"] for row in rows):
                raise ValueError(f"Selection leakage in {label}/{name}.")
            if matched is not None:
                evidence = matched["thermal"][name][label]
                if evidence["source_ids"] != [row["id"] for row in rows]:
                    raise ValueError(f"Matched clean references did not use the same images for {label}/{name}.")
                clean = evidence["conditions"]["observed"]["segmentation"]
                method = max((key for key in clean if not key.startswith("radflow") and not key.endswith("_shared_correction")),
                             key=lambda key: clean[key]["miou"])
                strongest[label][name] = {"model": method, "miou": clean[method]["miou"]}
        check_response = response_probe is not None and response_probe["panel"] == label
        cases = conditions
        if check_response:
            cases += tuple(f"response_{strength:+.2f}" for strength in strengths)
        provider = response_views if check_response else view_provider
        results[label] = score(pipes, panel, run, label, provider, cases,
                               record_source_confusions=cfg.get("record_source_confusions", False),
                               track_prediction_changes=cfg.get("track_prediction_changes", False))
    reference = (compare_strong(comparison_panels(run.parent / cfg["extra_clean_reference"]), run)
                 if "extra_clean_reference" in cfg else {})
    radiation = base_report.get("shared_radiometry_and_cascade", str(parent / "summary.json"))
    if matched is not None:
        radiation = str(run.parent / cfg["matched_protocol"] / "summary.json")
    save(run / "summary.json", {"status": "complete", "stage": "development_only", "arms": reports,
                               "development_semantics": results, "matched_correction_exact": True,
                               "extra_native_clean_reference": reference,
                               "strongest_clean_reference": strongest,
                               "shared_radiometry_and_frozen_cascade_source": radiation})
    state(run, "complete", kind=cfg.get("kind", "native_semantic_context"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "review"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"train": train, "review": review}[args.mode](args.run.resolve())
