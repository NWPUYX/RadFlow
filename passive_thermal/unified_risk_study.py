"""Audit RF25 and test observation-only scale selection with its frozen weights."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .axis_frequency import lowpass
from .column_correction import digest
from .comparison_runtime import precision
from .comparison_segmentation import make_segmentation
from .data import known_offsets
from .metrics import SegmentationMetrics
from .spectral_axis_study import restoration, semantics
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms, projection, propose
from .unified_semantic_study import semantic_key, validation
from .unified_study import COMPARISON, DATASETS, add_segmentation, rows_for, state


SCALES = (3, 4, 5, 6, 7, 8, 10, 12, 16)
METHODS = ("rf25", "raw", "projection", "rf19", "risk_global", "risk_local")
REFERENCES = {"mfnet": "tinn", "soda": "tinn", "fmb": "anythermal"}


def smoother_diagonal(profile, sigma):
    length = profile.size(-1)
    radius = min(3 * sigma, length - 1)
    indices = torch.arange(length, device=profile.device)
    offsets = torch.arange(-radius, radius + 1, device=profile.device, dtype=profile.dtype)
    kernel = (-.5 * (offsets / sigma).square()).softmax(0)
    view = F.pad(indices.view(1, 1, -1).to(profile.dtype), (radius, radius), mode="reflect").long()
    mapping = view.flatten().unfold(0, kernel.numel(), 1)
    diagonal = ((mapping == indices[:, None]) * kernel).sum(-1)
    # The reflected source indices for column j arise at j, -j and 2(n-1)-j.
    # Kernel interval sums avoid GPU scatter-add ordering differences.
    prefix = F.pad(kernel.cumsum(dim=0), (1, 0))
    last = length - 1
    stop = (radius + indices + 1).clamp_max(kernel.numel())
    start = (radius + indices - last).clamp_min(0)
    left = prefix[(radius - indices + 1).clamp_min(0)] * (indices > 0)
    right_start = (radius + last - indices).clamp_max(kernel.numel())
    right = (prefix[-1] - prefix[right_start]) * (indices < last)
    column_sum = prefix[stop] - prefix[start] + left + right
    return diagonal - column_sum / length


def estimate_levels(profile):
    signal = profile.reshape(-1, 1, profile.size(-1))
    # Median absolute first difference for independent uniform readout offsets.
    deviation = signal.diff(dim=-1).abs().median(dim=-1, keepdim=True).values
    normalizer = (12 ** .5) * (1 - 2 ** -.5)
    noise_variance = (deviation / normalizer).square().clamp_min((.5 / 255) ** 2)
    candidates = torch.cat([lowpass(signal, sigma) for sigma in SCALES], dim=1)
    diagonal = torch.stack([smoother_diagonal(signal, sigma) for sigma in SCALES], dim=0)
    risk = (candidates - signal).square() + 2 * noise_variance * diagonal
    mode = risk.mean(dim=-1).argmin(dim=1).view(-1, 1, 1)
    global_levels = candidates.gather(1, mode.expand(-1, 1, signal.size(-1)))
    local_risk = F.avg_pool1d(risk, 49, stride=1, padding=24, count_include_pad=False)
    weights = (-local_risk / (.035 * noise_variance)).softmax(dim=1)
    local_levels = (weights * candidates).sum(dim=1, keepdim=True)
    local_levels = local_levels - local_levels.mean(dim=-1, keepdim=True)
    return global_levels.view_as(profile), local_levels.view_as(profile)


def methods(pipeline, raw, prior):
    model = pipeline.candidate
    output, _, _, _, _, route = model.choices(raw, prior)
    active = (route == 1).view(-1, 1, 1, 1)
    fixed = projection(raw)
    baseline = output
    if active.any():
        latent = model.completion.features((fixed - .5) * 4)
        columns = model.completion.estimate(latent).unsqueeze(-2)
        rows = model.completion.estimate(latent.transpose(-1, -2)).unsqueeze(-1)
        raw_col, raw_row = axis_terms(raw)
        col_gap = raw_col - columns
        row_gap = (raw_row - rows).transpose(-1, -2)
        scene = fixed + columns + rows
        fixed_completion = (scene + lowpass(col_gap, pipeline.spectral_sigma)
                            + lowpass(row_gap, pipeline.spectral_sigma).transpose(-1, -2)).clamp(0, 1)
        baseline = torch.where(active, fixed_completion, output)
        col_levels = estimate_levels(col_gap)
        row_levels = estimate_levels(row_gap)
        proposed = [(scene + col + row.transpose(-1, -2)).clamp(0, 1)
                    for col, row in zip(col_levels, row_levels, strict=True)]
    else:
        proposed = (baseline, baseline)
    variants = {"rf25": baseline, "raw": raw, "projection": fixed, "rf19": prior}
    for name, value in zip(METHODS[-2:], proposed, strict=True):
        variants[name] = torch.where(active, value, baseline)
    return variants


def verify_weights(parent, previous):
    first = torch.load(previous / "weights/unified.pt", map_location="cpu", weights_only=True)
    second = torch.load(parent / "weights/unified.pt", map_location="cpu", weights_only=True)
    for component in ("proposal", "bias", "candidate"):
        a, b = first[component], second[component]
        if component == "candidate":
            a = {key: value for key, value in a.items() if not semantic_key(key)}
            b = {key: value for key, value in b.items() if not semantic_key(key)}
        if a.keys() != b.keys() or any(not torch.equal(a[key], b[key]) for key in a):
            raise RuntimeError(f"{parent.name} changed frozen component {component}.")
    if first["rf19_option"] != second["rf19_option"] or second["spectral_sigma"] != 6:
        raise RuntimeError(f"{parent.name} changed the selected radiometric branch.")


@torch.inference_mode()
def compare_strong(panels, run):
    report = {}
    for name, (classes, rows) in panels.items():
        reference = REFERENCES[name]
        state(run, "matched_semantic_reference", dataset=name, reference=reference)
        directory = COMPARISON / "jobs" / f"{reference}-{name}"
        path = directory / "selected.pt"
        if digest(path) != load(directory / "selected.json")["sha256"]:
            raise RuntimeError(f"Reference weight digest changed for {name}.")
        model = make_segmentation(reference, COMPARISON / "assets", classes).cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        values = {}
        for condition in ("observed", "0.06"):
            metric = SegmentationMetrics(classes)
            for row in rows:
                image = row["image"][None].cuda().float()
                if condition != "observed":
                    (r, c), _ = known_offsets(*image.shape[-2:], float(condition), f'paper-comparison:{row["id"]}')
                    image = image + (r[:, None] + c[None, :]).to(image)
                with precision():
                    add_segmentation(metric, model(image), row["label"])
            values[condition] = metric.result()["miou"]
        report[name] = {"model": reference, "miou": values}
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    first = run.parent / cfg["origin"]
    frozen = load(parent / "summary.json")
    original = load(first / "summary.json")
    verify_weights(parent, first)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(71210)
    state(run, "starting", parent_step=frozen["step"])
    pipeline = load_unified(parent / "weights/unified.pt", frozen["checkpoint_sha256"], "cuda")
    initial = load_unified(first / "weights/unified.pt", original["checkpoint_sha256"], "cuda")
    initial.spectral_sigma = pipeline.spectral_sigma
    selected = load(parent / "splits.json")
    panels = {}
    for dataset in DATASETS:
        manifest, rows = rows_for(dataset, "val")
        by_id = {row["id"]: row for row in rows}
        panels[dataset] = (manifest.classes, [by_id[index] for index in selected[dataset]["validation"]])
    for _, rows in panels.values():
        raw = rows[0]["image"][None].cuda().float()
        for signal in (raw, raw + .05 * torch.randn_like(raw[:, :, :1])):
            if not torch.equal(initial(signal), pipeline(signal)):
                raise RuntimeError("The RF25 correction differs from the RF23 control.")
    state(run, "replaying_rf25_selection")
    refitted = validation(pipeline, panels)
    discrepancy = max(abs(value - frozen["semantic_validation"][dataset][case])
                      for dataset, panel in refitted.items() for case, value in panel.items())
    if discrepancy > .0005:
        raise RuntimeError(f"RF25 selection replay differed by {discrepancy:.5f}.")
    before = validation(initial, panels)
    del initial
    audit = {"rf25_selected": refitted, "rf25_initial": before,
             "strong_same_panel": compare_strong(panels, run), "selection_replay_max_delta": discrepancy,
             "exact_frozen_radiometry": True, "checkpoint_sha256": frozen["checkpoint_sha256"]}
    save(run / "rf25-audit.json", audit)
    radiometry = restoration(pipeline, cfg, run, "cuda", methods)
    save(run / "restoration-development.json", radiometry)
    identifiers = {name: {"sources": selected[name]["validation"]} for name in DATASETS}
    metrics = semantics(pipeline, identifiers, run, "cuda", methods, METHODS)
    save(run / "segmentation-development.json", metrics)
    save(run / "summary.json", {"status": "complete", "stage": "development_only",
                               "checkpoint_sha256": frozen["checkpoint_sha256"], "audit": audit,
                               "scale_candidates_px": SCALES,
                               "radiometry": {split: {case: {name: result["summary"] for name, result in by_name.items()}
                                                      for case, by_name in cases.items()}
                                              for split, cases in radiometry.items()},
                               "semantic_conditions": metrics})
    state(run, "complete", kind="risk_probe")


if __name__ == "__main__":
    main()
