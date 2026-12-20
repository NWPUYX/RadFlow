"""Probe robust multi-lag row differences on top of frozen RF33."""

import argparse
from pathlib import Path

import torch

from .axis_attribution_study import OUTPUTS, evaluate, pooled_rows, radiometric_summary
from .blend_axis_study import paired_vertical_interval
from .row_refinement import apply_row, baseline
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms
from .unified_study import DATASETS, rows_for, state


STRENGTHS = {"derivative_050": .5, "derivative_100": 1.}
LAGS = (1, 2, 4)
LAG_WEIGHTS = (1., .5, .25)
PROBES = ("rf33", "projection", *STRENGTHS, *OUTPUTS[-3:])


def mirror(value, dimension):
    return torch.cat((value, value.flip(dimension)), dim=dimension)


def gradient_row_update(raw, initial, ridge=.15, max_dn=3.):
    """Integrate robust differences while shrinking weakly observed low frequencies."""
    height = raw.size(-2)
    _, applied = axis_terms(initial - raw)
    applied = mirror(applied.squeeze(-1), -1)
    extended = mirror(raw, -2)
    frequency = torch.fft.rfftfreq(2 * height, device=raw.device, dtype=raw.dtype)
    numerator = torch.zeros_like(torch.fft.rfft(applied))
    denominator = torch.full_like(frequency, ridge)
    for lag, weight in zip(LAGS, LAG_WEIGHTS, strict=True):
        differences = extended.roll(-lag, dims=-2) - extended
        middle = (differences.median(dim=-1).values - (-differences).median(dim=-1).values) / 2
        residual = middle + applied.roll(-lag, dims=-1) - applied
        derivative = torch.polar(torch.ones_like(frequency), 2 * torch.pi * frequency * lag) - 1
        numerator = numerator + weight * derivative.conj() * torch.fft.rfft(residual)
        denominator = denominator + weight * derivative.abs().square()
    estimated = torch.fft.irfft(numerator / denominator, n=2 * height)[..., :height]
    limited = estimated.clamp(-max_dn / 510, max_dn / 510)
    return -(limited - limited.mean(dim=-1, keepdim=True)).unsqueeze(-1)


def controls(pipeline, raw, prior):
    start, active, fixed = baseline(pipeline.axis, raw, prior)
    rf33 = apply_row(pipeline.row_refiner, raw, start, active)
    result = {"rf33": rf33, "projection": fixed}
    if not active.any():
        return {**result, **dict.fromkeys(STRENGTHS, rf33)}
    update = gradient_row_update(raw, rf33)
    for name, weight in STRENGTHS.items():
        result[name] = torch.where(active, (rf33 + weight * update).clamp(0, 1), rf33)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    frozen = load(parent / "summary.json")
    if frozen["status"] != "complete":
        raise RuntimeError("The RF33 parent was not selected and evaluated.")
    state(run, "starting_gradient_probe")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(parent / "weights/unified.pt", frozen["checkpoint_sha256"], "cuda")
    panel_path = run.parent / cfg["evaluation_panel"] / "splits.json"
    expanded = load(panel_path)
    panels = {}
    for name in DATASETS:
        manifest, rows = rows_for(name, "val")
        source = {row["id"]: row for row in rows}
        panels[name] = (manifest.classes, [source[key] for key in expanded[name]["source_ids"]])
    records, segmentation, routes = evaluate(
        run, pipeline.axis.base, panels, lambda _, raw, prior: controls(pipeline, raw, prior), PROBES, "rf33")
    save(run / "restoration-development.json", records)
    save(run / "segmentation-development.json", segmentation)
    pooled = {case: pooled_rows(records, case, PROBES)
              for case in ("observed", "0.06", "additive_mixed", "author_script")}
    save(run / "summary.json", {"status": "complete", "stage": "expanded_development_only",
                               "checkpoint_sha256": frozen["checkpoint_sha256"], "lags": LAGS,
                               "segmentation": segmentation, "routes": routes,
                               "radiometry": {case: {name: radiometric_summary(value["rows"]) for name, value in scores.items()}
                                              for case, scores in pooled.items()},
                               "radiometry_by_domain": {
                                   name: {case: {key: radiometric_summary(rows) for key, rows in levels.items()}
                                          for case, levels in cases.items()} for name, cases in records.items()},
                               "paired_vertical_safety": paired_vertical_interval(
                                   pooled["additive_mixed"], "rf33", STRENGTHS)})
    state(run, "complete", kind="gradient_row_probe")


if __name__ == "__main__":
    main()
