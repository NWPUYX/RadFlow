"""Evaluate an edge-masked column residual on the frozen unified checkpoint."""

import argparse
from pathlib import Path

import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import OUTPUTS, evaluate, pooled_rows, radiometric_summary
from .axis_refinement import additive_mask
from .blend_axis_study import paired_vertical_interval
from .gradient_row_study import LAGS, LAG_WEIGHTS, gradient_row_update, mirror
from .gradient_transfer_study import ClassCoverageMetrics
from .study import load, save
from .unified_inference import load_unified
from .unified_radflow import axis_terms, projection
from .unified_study import state


ARMS = ("frozen", "column_plain", "column_masked", "projection", *OUTPUTS[-3:])
CASES = ("observed", "0.06", "additive_mixed", "author_script")


def difference(profile, lag):
    return profile.roll(-lag, dims=-1) - profile


def adjoint(profile, lag):
    return profile.roll(lag, dims=-1) - profile


def weighted_ridge(residuals, weights, ridge, lags=LAGS):
    """Solve the weighted mirrored difference equations for one row per frame."""
    rhs = sum(adjoint(weight * residual, lag)
              for lag, residual, weight in zip(lags, residuals, weights, strict=True))
    estimate = torch.zeros_like(rhs)
    remaining = rhs
    direction = rhs
    energy = remaining.square().sum(-1, keepdim=True)
    for _ in range(24):
        response = ridge * direction + sum(adjoint(weight * difference(direction, lag), lag)
                                           for lag, weight in zip(lags, weights, strict=True))
        scale = energy / (direction * response).sum(-1, keepdim=True).clamp_min(1e-20)
        estimate = estimate + scale * direction
        remaining = remaining - scale * response
        next_energy = remaining.square().sum(-1, keepdim=True)
        direction = remaining + (next_energy / energy.clamp_min(1e-20)) * direction
        energy = next_energy
    return estimate


def masked_column_update(raw, initial, edge_dn=8., ridge=.15, max_dn=3.):
    """Repeat the horizontal stripe difference across scene-supported rows."""
    width = raw.size(-1)
    applied, _ = axis_terms(initial - raw)
    applied = mirror(applied.squeeze(-2), -1)
    observed = mirror(raw, -1)
    guide = mirror(projection(raw), -1)
    residuals, weights = [], []
    for lag, strength in zip(LAGS, LAG_WEIGHTS, strict=True):
        scene_step = difference(guide, lag)
        usable = scene_step.abs() <= edge_dn / 255
        samples = difference(observed, lag).masked_fill(~usable, float("nan"))
        midpoint = (samples.nanmedian(dim=-2).values - (-samples).nanmedian(dim=-2).values) / 2
        residuals.append(midpoint.nan_to_num() + difference(applied, lag))
        fraction = usable.float().mean(dim=-2)
        weights.append(strength * torch.where(fraction >= .25, fraction, 0.))
    estimated = weighted_ridge(residuals, weights, ridge)[..., :width]
    limited = estimated.clamp(-max_dn / 510, max_dn / 510)
    return -(limited - limited.mean(dim=-1, keepdim=True)).unsqueeze(-2)


def controls(pipeline, raw, prior):
    initial, _, fixed = pipeline.correction_with_prior(raw, prior)
    selected = additive_mask(pipeline.row.axis.base, raw, prior)
    active = selected & (initial != raw).any(dim=(-2, -1), keepdim=True)
    result = {"frozen": initial, "projection": fixed, "column_plain": initial, "column_masked": initial}
    if active.any():
        plain = gradient_row_update(raw.transpose(-1, -2), initial.transpose(-1, -2)).transpose(-1, -2)
        masked = masked_column_update(raw, initial)
        for name, update in (("column_plain", plain), ("column_masked", masked)):
            result[name] = torch.where(active, (initial + update).clamp(0, 1), initial)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    checked = load(parent.parent / "summary.json")
    anchor = load(parent / "summary.json")
    sha = anchor["checkpoint_sha256"]
    if checked["status"] != "complete" or sha != checked["arms"]["frozen"]["checkpoint_sha256"]:
        raise RuntimeError("RF38 must start from the audited RF37 frozen arm.")
    state(run, "starting_column_gradient_probe")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = load_unified(parent / "weights/unified.pt", sha, "cuda")
    base = pipeline.row.axis.base
    report = {}
    for panel, folder in cfg["panels"].items():
        panels = comparison_panels(run.parent / folder)
        raw, semantics, routes = evaluate(run, base, panels, lambda _, x, prior: controls(pipeline, x, prior),
                                          ARMS, "frozen", ClassCoverageMetrics)
        save(run / f"{panel}-restoration.json", raw)
        save(run / f"{panel}-segmentation.json", semantics)
        restoration = {}
        for case in CASES:
            pooled = pooled_rows(raw, case, ARMS)
            if case in ("observed", "author_script"):
                for method in ("column_plain", "column_masked"):
                    if pooled[method] != pooled["frozen"]:
                        raise RuntimeError(f"{method} changed the preserved {panel}/{case} outputs.")
            restoration[case] = {
                "pooled": {method: radiometric_summary(rows["rows"]) for method, rows in pooled.items()},
                "by_domain": {name: {method: radiometric_summary(rows) for method, rows in cases[case].items()}
                              for name, cases in raw.items()},
                "vertical_edge_paired": paired_vertical_interval(pooled, "frozen", ("column_plain", "column_masked")),
            }
        report[panel] = {"restoration": restoration, "segmentation": semantics, "legacy_routes": routes}
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": sha, "panels": report})
    state(run, "complete", kind="column_gradient_probe")


if __name__ == "__main__":
    main()
