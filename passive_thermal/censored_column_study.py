"""Estimate column residuals from valid paired samples before saturated filling."""

import argparse
from pathlib import Path

import torch

from .additive_evidence_study import comparison_panels
from .axis_attribution_study import OUTPUTS, evaluate, pooled_rows, radiometric_summary
from .axis_refinement import additive_mask
from .bidirectional_radflow import BidirectionalRadFlow
from .censored_recovery import censored_outputs
from .censored_recovery_study import external_replay, paired_summary
from .column_gradient_study import difference, weighted_ridge
from .directional_recovery_study import saturation_interval
from .gradient_row_study import LAGS, LAG_WEIGHTS, mirror
from .gradient_transfer_study import ClassCoverageMetrics
from .study import load, save
from .unified_inference import load_unified
from .unified_study import state
from .weak_additive import dual_coherence
from .weak_additive_study import CASES, additional_views


PROBES = ("valid_pairs", "corroborated")


def symmetric_median(values, dim):
    return (values.nanmedian(dim=dim).values - (-values).nanmedian(dim=dim).values) * .5


def column_residuals(raw, before_fill, ridge=.15, max_dn=1.5, *, lags=LAGS, lag_weights=LAG_WEIGHTS):
    """Fit residual differences only where both raw and corrected samples are linear."""
    width = raw.size(-1)
    margin = .5 / 255
    usable = (raw > margin) & (raw < 1 - margin) & (before_fill > margin) & (before_fill < 1 - margin)
    usable = mirror(usable, -1)
    signal = mirror(before_fill, -1)
    residuals, weights, corroborated = [], [], []
    for lag, strength in zip(lags, lag_weights, strict=True):
        valid_pair = usable & usable.roll(-lag, dims=-1)
        values = difference(signal, lag).masked_fill(~valid_pair, float("nan"))
        residual = symmetric_median(values, -2)
        support = valid_pair.float().mean(-2)
        weight = strength * torch.where(support >= .25, support, 0.)
        band_medians = torch.stack([symmetric_median(band, -2) for band in torch.tensor_split(values, 4, dim=-2)])
        spread = symmetric_median((band_medians - residual).abs(), 0).nan_to_num()
        band_support = band_medians.isfinite().sum(0)
        confidence = torch.where(band_support >= 2, 1 / (1 + (spread * (255 / 8)).square()), 0.)
        residuals.append(residual.nan_to_num())
        weights.append(weight)
        corroborated.append(weight * confidence)
    updates = {}
    for name, supported in (("valid_pairs", weights), ("corroborated", corroborated)):
        estimate = weighted_ridge(residuals, supported, ridge, lags)[..., :width]
        limited = estimate.clamp(-max_dn / 510, max_dn / 510)
        updates[name] = -(limited - limited.mean(-1, keepdim=True)).unsqueeze(-2)
    return updates


def controls(pipeline, raw, prior):
    restored, _, fixed = pipeline.correction_with_prior(raw, prior)
    base = pipeline.row.axis.base
    clip_fraction = ((raw == 0) | (raw == 1)).float().mean(dim=(-2, -1), keepdim=True)
    active = additive_mask(base, raw, prior) & (clip_fraction >= .005)
    active = active & (restored != raw).any(dim=(-2, -1), keepdim=True)
    result = {"packed": restored, "projection": fixed, **dict.fromkeys(PROBES, restored)}
    if not active.any():
        return result
    active = active & (dual_coherence(raw) >= 6.).view(-1, 1, 1, 1)
    if not active.any():
        return result
    before_fill, _, _ = BidirectionalRadFlow.correction_with_prior(pipeline, raw, prior)
    for name, update in column_residuals(raw, before_fill).items():
        corrected = (before_fill + update).clamp(0, 1)
        filled = censored_outputs(raw, corrected, active, directional=True)["dominant_axis"]
        result[name] = torch.where(active, filled, restored)
    return result


@torch.inference_mode()
def main(provider=controls, probes=PROBES, kind="censored_column_probe"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    cfg = load(run / "config.json")
    parent = run.parent / cfg["parent"]
    review = load(parent.parent / "summary.json")
    selected = load(parent / "summary.json")
    sha = selected["checkpoint_sha256"]
    if (review["status"] != "complete" or not review["matched_correction_exact"] or
            review["arms"][parent.name]["checkpoint_sha256"] != sha):
        raise RuntimeError("RF45 requires the audited RF44 supervised checkpoint.")
    state(run, f"preparing_{kind}")
    torch.backends.cuda.matmul.allow_tf32 = True
    packed = load_unified(parent / "weights/unified.pt", sha, "cuda")
    base = packed.row.axis.base
    arms = ("packed", *probes, "projection", *OUTPUTS[-3:])
    trials = external_replay(run, packed, run.parent / cfg["radiometric_development"],
                             provider, probes, protect_unsaturated=False, baseline="packed")
    per_frame = load(run / "infrared-replay.json")
    for condition, result in trials.items():
        for region in ("vertical_edge", "low_texture"):
            result[f"{region}_source_interval"] = saturation_interval(per_frame[condition], region, ("packed", *probes))
    results = {}
    for panel, source in cfg["thermal_panels"].items():
        inputs = comparison_panels(run.parent / source)
        restoration, semantics, routes = evaluate(run, base, inputs, lambda _, raw, prior: provider(packed, raw, prior),
                                                  arms, "packed", ClassCoverageMetrics, view_provider=additional_views,
                                                  semantic_conditions=("observed", "0.006", "0.06"))
        save(run / f"{panel}-restoration.json", restoration)
        save(run / f"{panel}-semantic.json", semantics)
        results[panel] = {"pooled": {case: paired_summary(pooled_rows(restoration, case, arms), probes, "packed")
                                   for case in CASES},
                          "by_domain": {name: {case: {method: radiometric_summary(rows) for method, rows in options.items()}
                                               for case, options in cases.items()} for name, cases in restoration.items()},
                          "semantics": semantics, "routes": routes}
    save(run / "summary.json", {"status": "complete", "checkpoint_sha256": sha,
                               "infrared_development": trials, "thermal_clipped_development": results})
    state(run, "complete", kind=kind)


if __name__ == "__main__":
    main()
