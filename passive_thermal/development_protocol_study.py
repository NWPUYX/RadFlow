"""Benchmark one frozen RadFlow bundle under the official recipes on development scenes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .additive_evidence_study import comparison_panels
from .censored_recovery_study import external_replay
from .column_correction import digest
from .comparison_cascade import cascade_preprocessor
from .comparison_restoration import make_model
from .comparison_runtime import precision
from .comparison_segmentation import make_segmentation
from .data import known_offsets
from .gain_eval import score_restoration
from .gradient_transfer_study import ClassCoverageMetrics
from .semantic_interpolation_study import equal_state, verified_checkpoint, verify_pair
from .study import load, save
from .unified_inference import load_unified
from .unified_study import COMPARISON, DATASETS, add_segmentation, common_segmenter, state


SEMANTIC_REFERENCES = {"mfnet": ("tinn", "anythermal", "unip_s"), "soda": ("tinn", "anythermal", "unip_s"),
                       "fmb": ("anythermal", "unip_s")}
CASCADE_REFERENCES = ("original", "projection", "ascnet", "radflow_rf19")


class ImageScore(ClassCoverageMetrics):
    def __init__(self, classes):
        super().__init__(classes)
        self.sources = []

    def add(self, *args, **kwargs):
        before = self.confusion.clone()
        super().add(*args, **kwargs)
        self.sources.append((self.confusion - before).flatten().tolist())


def paired_results(meters, draws, block_draws=None):
    def sampled_miou(metric, samples):
        matrix = (samples @ np.asarray(metric.sources)).reshape(-1, metric.classes, metric.classes)
        diag = np.diagonal(matrix, axis1=-2, axis2=-1)
        union = matrix.sum(axis=1) + matrix.sum(axis=2) - diag
        return (diag / np.maximum(union, 1)).sum(-1) / np.maximum((union > 0).sum(-1), 1)

    result = {arm: meter.result() for arm, meter in meters.items()}
    candidate = sampled_miou(meters["radflow"], draws)
    blocked = sampled_miou(meters["radflow"], block_draws) if block_draws is not None else None
    for arm, metric in meters.items():
        if arm != "radflow":
            delta = candidate - sampled_miou(metric, draws)
            result[arm]["paired_radflow_minus_reference_95"] = np.quantile(delta, (.025, .975)).tolist()
            result[arm]["radflow_minus_reference"] = result["radflow"]["miou"] - result[arm]["miou"]
            if blocked is not None:
                delta = blocked - sampled_miou(metric, block_draws)
                result[arm]["paired_radflow_minus_reference_block_95"] = np.quantile(delta, (.025, .975)).tolist()
    return result


def matched_model(method, name, classes):
    folder = COMPARISON / "jobs" / f"{method}-{name}"
    weight = folder / "selected.pt"
    sha = load(folder / "selected.json")["sha256"]
    if digest(weight) != sha:
        raise ValueError(f"Reference checkpoint changed: {method}/{name}.")
    model = make_segmentation(method, COMPARISON / "assets", classes).cuda().eval()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    return model, sha


def protocol_input(row, condition):
    raw = row["image"][None].float().clone()
    if condition != "observed":
        (vertical, horizontal), _ = known_offsets(*raw.shape[-2:], float(condition), f'paper-comparison:{row["id"]}')
        raw[0] += (vertical[:, None] + horizontal[None, :]).to(raw.dtype)
    return raw.cuda()


def report_panel(run, pipe, group_name, domain, group, semantic, preproc, common, conditions, anchor=None,
                 source_blocks=None, reference_on_corrected=False, allow_unbounded_change=False):
    classes, rows = group
    rng = np.random.default_rng(661212)
    repeats = rng.integers(len(rows), size=(2000, len(rows)))
    draws = np.stack([np.bincount(indices, minlength=len(rows)) for indices in repeats])
    block_draws = None
    if source_blocks is not None:
        _, indexed = np.unique([source_blocks[row["id"]] for row in rows], return_inverse=True)
        blocks = int(indexed.max()) + 1
        repeats = rng.integers(blocks, size=(2000, blocks))
        block_draws = np.stack([np.bincount(indices, minlength=blocks)[indexed] for indices in repeats])
    results, source_counts = {}, {}
    for condition in conditions:
        state(run, "matched_development_protocol", panel=group_name, dataset=domain, condition=condition)
        joint = {name: ImageScore(classes) for name in ("radflow", *semantic)}
        anchor_name = "radflow_before_guard" if allow_unbounded_change else "radflow_rf65"
        if anchor is not None:
            joint[anchor_name] = ImageScore(classes)
        if reference_on_corrected:
            joint.update({f"{name}_shared_correction": ImageScore(classes) for name in semantic})
        cascade = {name: ImageScore(classes) for name in ("radflow", *preproc)} if common is not None else {}
        identity = 0
        safety = []
        for row in rows:
            raw = protocol_input(row, condition)
            with precision():
                corrected, logits = pipe(raw, domain)
                same_input = torch.equal(raw, corrected)
                identity += same_input
                add_segmentation(joint["radflow"], logits, row["label"])
                if anchor is not None:
                    anchor_frame, anchor_logits = anchor(raw, domain)
                    allowed = (allow_unbounded_change and ((raw < 0) | (raw > 1)).any() and
                               not torch.equal(raw, anchor_frame))
                    if not allowed and not torch.equal(corrected, anchor_frame):
                        raise RuntimeError(f"Correction changed outside its allowed route for {row['id']}/{condition}.")
                    add_segmentation(joint[anchor_name], anchor_logits, row["label"])
                for method, model in semantic.items():
                    prediction = model(raw)
                    add_segmentation(joint[method], prediction, row["label"])
                    if reference_on_corrected:
                        shared = prediction if same_input else model(corrected)
                        add_segmentation(joint[f"{method}_shared_correction"], shared, row["label"])
                if common is not None:
                    inputs = [corrected, *(proc(raw) if proc is not None else raw for proc in preproc.values())]
                    prediction = common(torch.cat(inputs))
                    for meter, value in zip(cascade.values(), prediction.split(1), strict=True):
                        add_segmentation(meter, value, row["label"])
            if anchor is not None:
                clean = row["image"][None].cuda().float()
                fixed_bias = anchor.row.axis.base.bias(raw)[0].clamp(0, 1)
                regions = score_restoration(clean, corrected.clamp(0, 1), fixed_bias, worsening_tolerance_dn=2)
                safety.append({name: {key: int(regions[name][key].item()) for key in ("pixels", "worsened_pixels")}
                               for name in ("vertical_edge", "low_texture")})
        methods = {"segmentation": joint}
        if common is not None:
            methods["frozen_cascade"] = cascade
        results[condition] = {task: paired_results(meters, draws, block_draws) for task, meters in methods.items()}
        results[condition]["exact_input_count"] = identity
        source_counts[condition] = {task: {name: score.sources for name, score in meters.items()}
                                    for task, meters in methods.items()}
        if safety:
            results[condition]["radiometric_safety"] = {
                name: sum(row[name]["worsened_pixels"] for row in safety) / max(1, sum(row[name]["pixels"] for row in safety))
                for name in ("vertical_edge", "low_texture")}
            source_counts[condition]["radiometric_safety"] = safety
    return {"source_ids": [row["id"] for row in rows], "conditions": results}, source_counts


def matched_restoration(method):
    folder = COMPARISON / "jobs" / method
    path = folder / "selected.pt"
    sha = load(folder / "selected.json")["sha256"]
    if digest(path) != sha:
        raise ValueError(f"Restoration reference changed: {method}.")
    model = make_model(method, COMPARISON / "assets")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.cuda().eval(), sha


def padded_restoration(model, raw, multiple):
    height, width = raw.shape[-2:]
    padded = F.pad(raw, (0, (-width) % multiple, 0, (-height) % multiple), mode="replicate")
    return model(padded)[..., :height, :width].clamp(0, 1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    previous, path, bundle = verified_checkpoint(parent)
    sha = previous["checkpoint_sha256"]
    if cfg.get("checkpoint_sha256", sha) != sha:
        raise ValueError("The preregistered unified checkpoint changed.")
    state(run, "loading_frozen_protocol_candidate")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = load_unified(path, sha, "cuda")
    correction_parent, anchor = parent, None
    guard_review = "unbounded_edge_parent" in cfg
    if "correction_parent" in cfg:
        correction_parent = run.parent / cfg["correction_parent"]
        anchor_root = run.parent / cfg["unbounded_edge_parent"] if guard_review else correction_parent
        record, anchor_path, anchor_bundle = verified_checkpoint(anchor_root)
        if bundle["provenance"]["parent_checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("The frozen candidate's correction provenance differs from the reference.")
        new_guard_keys = {"unbounded_edge_amount", "unbounded_edge_floor_dn"} - anchor_bundle.keys() if guard_review else set()
        comparable = {key: value for key, value in bundle.items() if key not in new_guard_keys}
        verify_pair(anchor_bundle, comparable)
        if guard_review and not equal_state(anchor_bundle["candidate"], comparable["candidate"]):
            raise ValueError("The unbounded edge guard changed existing model tensors.")
        anchor = load_unified(anchor_path, record["checkpoint_sha256"], "cuda")
    protocol = COMPARISON / "config.json"
    conditions = load(protocol)["segmentation_conditions"]
    locked_splits = {}
    if "frozen_splits_sha256" in cfg:
        for name, folder in cfg["thermal_panels"].items():
            split = run.parent / folder / "splits.json"
            if digest(split) != cfg["frozen_splits_sha256"].get(name):
                raise ValueError(f"The preregistered development membership changed for {name}.")
            locked_splits[name] = load(split)
    inputs = {name: comparison_panels(run.parent / folder) for name, folder in cfg["thermal_panels"].items()}
    preproc = {method: cascade_preprocessor(COMPARISON, method) for method in CASCADE_REFERENCES}
    semantic_scores, reference_hashes, segmenter_hashes = {}, {}, {}
    for domain in DATASETS:
        classes = inputs[next(iter(inputs))][domain][0]
        references = {name: matched_model(name, domain, classes) for name in SEMANTIC_REFERENCES[domain]}
        semantic = {name: arm[0] for name, arm in references.items()}
        reference_hashes[domain] = {name: arm[1] for name, arm in references.items()}
        common, common_hash = common_segmenter(domain, classes) if domain in ("mfnet", "soda") else (None, None)
        segmenter_hashes[domain] = common_hash
        semantic_scores[domain] = {}
        for panel, group in inputs.items():
            blocks = locked_splits[panel][domain]["source_blocks"] if panel in locked_splits else None
            scores, counts = report_panel(run, pipe, panel, domain, group[domain], semantic, preproc, common, conditions,
                                          anchor, blocks, cfg.get("shared_reference_correction", False), guard_review)
            semantic_scores[domain][panel] = scores
            save(run / f"{domain}-{panel}-confusions.json", counts)
        del references, semantic, common
    matched, matched_sha = matched_restoration("ascnet_matched")
    restormer, restormer_sha = matched_restoration("restormer")
    probes = ("ascnet", "ascnet_matched", "restormer", "projection", "input")

    def restoration_controls(_, raw, prior):
        return {"radflow": pipe.correction_with_prior(raw, prior)[0], "ascnet": preproc["ascnet"](raw),
                "ascnet_matched": padded_restoration(matched, raw, 16),
                "restormer": padded_restoration(restormer, raw, 8), "projection": preproc["projection"](raw),
                "input": raw}

    restoration = external_replay(run, pipe, run.parent / cfg["radiometric_development"], restoration_controls,
                                  probes, baseline="radflow", protect_unsaturated=False)
    saved = load(correction_parent / "infrared-replay.json")
    for case, arms in load(run / "infrared-replay.json").items():
        if saved[case]["common_shift"] != arms["radflow"]:
            raise RuntimeError(f"Frozen correction reference failed to replay on {case}.")
    save(run / "summary.json", {"status": "complete", "stage": "development_only", "checkpoint_sha256": sha,
                               "protocol_sha256": digest(protocol), "semantic_reference_sha256": reference_hashes,
                               "cascade_segmenter_sha256": segmenter_hashes,
                               "restoration_reference_sha256": {"ascnet_matched": matched_sha, "restormer": restormer_sha},
                               "thermal": semantic_scores, "infrared": restoration})
    state(run, "complete", kind="matched_three_task_development_protocol")


if __name__ == "__main__":
    main()
