"""Separate frozen semantic evidence from class decision bias on development data."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .additive_evidence_study import comparison_panels
from .comparison_runtime import precision
from .gradient_transfer_study import ClassCoverageMetrics
from .study import load, save
from .unified_inference import load_unified
from .unified_risk_study import compare_strong
from .unified_study import DATASETS, rows_for, state
from .weak_additive_study import additional_views


CONDITIONS = ("observed", "0.006", "0.06")
SCALES = (0., .05, .10, .20, .35, .50, .75)


def prior_offset(counts, device):
    tally = torch.as_tensor(counts, dtype=torch.float32, device=device)
    known = tally > 0
    if not known.any():
        raise ValueError("The class prior requires training labels.")
    log_prior = (tally.clamp_min(1) / tally.sum()).log()
    return torch.where(known, log_prior[known].mean() - log_prior, 0.).view(1, len(tally), 1, 1)


class MarginAudit:
    bins = 193

    def __init__(self, classes):
        self.classes = classes
        self.positive = torch.zeros((classes, self.bins), device="cuda", dtype=torch.long)
        self.total = torch.zeros_like(self.positive)
        self.ranks = torch.zeros((classes, classes), device="cuda", dtype=torch.long)

    def add(self, logits, target):
        label = target.cuda().flatten()
        kept = label != 255
        target = label[kept]
        values = logits[0].flatten(1)[:, kept]
        columns = torch.arange(self.classes, device=values.device)[:, None]
        top, ranked = values.topk(2, dim=0)
        opponent = torch.where(columns == ranked[:1], top[1:2], top[:1])
        margin = ((values - opponent + 24) * 4).long().clamp(0, self.bins - 1)
        encoded = self.bins * columns + margin
        dims = (self.classes, self.bins)
        self.total += torch.bincount(encoded.flatten(), minlength=self.classes*self.bins).view(dims)
        actual = torch.arange(len(target), device=target.device)
        self.positive += torch.bincount(encoded[target, actual], minlength=self.classes*self.bins).view(dims)
        truth = values[target, actual]
        rank = ((values > truth) | ((values == truth) & (columns < target))).sum(dim=0)
        self.ranks += torch.bincount(target*self.classes + rank, minlength=self.classes**2).view(self.classes, self.classes)

    def result(self):
        result = []
        positive, total, ranks = (value.cpu().numpy() for value in (self.positive, self.total, self.ranks))
        for label, (truth, all_pixels, positions) in enumerate(zip(positive, total, ranks, strict=True)):
            n = int(truth.sum())
            if n == 0:
                result.append({"label": label, "support": 0})
                continue
            hit, candidates = np.cumsum(truth[::-1]), np.cumsum(all_pixels[::-1])
            p = hit / np.maximum(candidates, 1)
            ap = float((p * truth[::-1]).sum() / n)
            iou = hit / (n + candidates - hit)
            result.append({"label": label, "support": n, "top1": float(positions[0]/n), "top3": float(positions[:3].sum()/n),
                           "top5": float(positions[:5].sum()/n), "margin_average_precision": ap,
                           "one_class_offset_upper_iou": float(iou.max()),
                           "approximate_oracle_logit_offset": float((int(iou.argmax()) - 96) / 4)})
        return result


def validation_panels(path):
    selected = load(path)
    result = {}
    for name in DATASETS:
        manifest, available = rows_for(name, "val")
        index = {row["id"]: row for row in available}
        result[name] = (manifest.classes, [index[key] for key in selected[name]["validation"]])
    return result


@torch.inference_mode()
def evaluate(run, pipeline, input_sets, frequencies, scales, panel, diagnose=False):
    results, audits = {}, {}
    for name, (classes, rows) in input_sets.items():
        state(run, "scoring_semantic_margins", panel=panel, dataset=name)
        if len(frequencies[name]["pixel_count_by_id"]) != classes:
            raise ValueError(f"Training class count differs from the output schema for {name}.")
        offset = prior_offset(frequencies[name]["pixel_count_by_id"], "cuda")
        meter = {condition: {scale: ClassCoverageMetrics(classes) for scale in scales} for condition in CONDITIONS}
        audit = MarginAudit(classes) if diagnose else None
        for index, row in enumerate(rows):
            clean = row["image"][None].cuda().float()
            target = row["label"]
            for condition, raw in additional_views(clean, row["id"], index):
                if condition not in meter:
                    continue
                with precision():
                    restored, logits = pipeline(raw, name)
                if index == 0 and not torch.equal(restored, pipeline(raw)):
                    raise RuntimeError(f"Restoration and semantic entry points diverged for {name}/{condition}.")
                if condition == "observed" and audit is not None:
                    audit.add(logits, target)
                for scale, scores in meter[condition].items():
                    prediction = (logits + scale * offset).argmax(1, keepdim=True).cpu()
                    scores.add({"label": prediction}, target[None], 255, False, selection=True)
        results[name] = {condition: {str(scale): scores.result() for scale, scores in values.items()}
                         for condition, values in meter.items()}
        if audit is not None:
            audits[name] = audit.result()
    return results, audits


def select_scale(results):
    return max(SCALES, key=lambda alpha: (np.mean([values[str(alpha)]["miou"] for group in results.values()
                                                 for values in group.values()]), -alpha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    old = load(parent / "summary.json")
    if old["status"] != "complete":
        raise RuntimeError("One completed frozen checkpoint is required.")
    state(run, "preparing_semantic_margin_diagnosis")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(parent / "weights/unified.pt", old["checkpoint_sha256"], "cuda")
    frequencies = load(run.parent / cfg["class_prior_source"] / "summary.json")["training_class_exposure"]
    selected_inputs = validation_panels(run.parent / cfg["validation_splits"])
    calibration, _ = evaluate(run, pipeline, selected_inputs, frequencies, SCALES, "calibration")
    chosen = select_scale(calibration)
    scales = tuple(dict.fromkeys((0., chosen)))
    save(run / "calibration.json", {"scales": SCALES, "selected": chosen, "semantic": calibration})
    report = {}
    panels = {}
    for cohort, name in cfg["thermal_panels"].items():
        panels[cohort] = comparison_panels(run.parent / name)
        for domain, (_, rows) in panels[cohort].items():
            if {row["id"] for row in rows} & {row["id"] for row in selected_inputs[domain][1]}:
                raise ValueError(f"Prior calibration and review overlap on {cohort}/{domain}.")
        metrics, ranks = evaluate(run, pipeline, panels[cohort], frequencies, scales, cohort, diagnose=True)
        report[cohort] = {"semantic": metrics, "class_margins_on_observed": ranks}
    del pipeline
    torch.cuda.empty_cache()
    for cohort, panel in panels.items():
        references = compare_strong(panel, run)
        report[cohort]["strong_reference_observed"] = {domain: value["miou"]["observed"]
                                                       for domain, value in references.items()}
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": old["checkpoint_sha256"],
                               "selected_prior_scale": chosen, "development": report})
    state(run, "complete", kind="semantic_margin_probe")


if __name__ == "__main__":
    main()
