"""Predict the absolute repair, harm, and neither probabilities for expanded proposals."""

import torch
from torch.nn import functional as F

from .comparison_runtime import precision
from .development_protocol_study import protocol_input
from .semantic_candidate_expansion import FEATURES, SemanticCandidateExpansionRadFlow, expansion_inputs


OUTCOMES = 3


@torch.no_grad()
def outcome_sample(pipe, domain, row, case, phase, cap, supported):
    raw = protocol_input(row, case)
    with precision():
        _, _, incumbent, candidates, shared, features = expansion_inputs(pipe, raw, domain)
    target = row["label"].to(incumbent.device)[None, None].expand_as(candidates)
    reference = incumbent[:, None].expand_as(candidates)
    target, reference, candidates = target.flatten(), reference.flatten(), candidates.flatten()
    eligible = shared.flatten() & (target != 255) & supported[reference, candidates]
    outcome = torch.where(candidates == target, 0, torch.where(reference == target, 1, 2))
    group = OUTCOMES * reference + outcome
    selection, weights = [], []
    for key in group[eligible].unique():
        positions = torch.where(eligible & (group == key))[0]
        taken = min(len(positions), cap)
        steps = torch.arange(taken, device=positions.device) * len(positions) // taken
        selection.append(positions[(steps + phase) % len(positions)])
        weights.append(torch.full((taken,), len(positions) / taken, device=positions.device, dtype=torch.float64))
    at = torch.cat(selection) if selection else reference[:0]
    mass = torch.cat(weights) if weights else features.new_empty(0, dtype=torch.float64)
    return reference[at], candidates[at], features.reshape(-1, FEATURES)[at], outcome[at], mass, outcome[eligible].bincount(minlength=OUTCOMES)


def outcome_logits(features, incumbent, proposed, weight, bias):
    with torch.autocast(device_type=features.device.type, enabled=False):
        scores = torch.einsum("...f,kf->...k", features.float(), weight.float())
    return scores + bias[incumbent, proposed]


def fit_outcomes(samples, supported):
    fields = tuple(zip(*samples, strict=True))
    incumbent, proposed, features, outcome, mass = (torch.cat(values) for values in fields[:5])
    counts = torch.stack(fields[-1]).sum(0)
    if not len(outcome) or (counts == 0).any():
        raise ValueError("Repair, harm, and neither all require real calibration examples.")
    represented = mass.new_zeros(OUTCOMES).scatter_add_(0, outcome, mass)
    if not torch.allclose(represented, counts.double(), rtol=1.e-10, atol=1.e-6):
        raise ValueError("Sampled proposals did not retain population outcome counts.")
    mass = mass / mass.sum()
    weight = torch.zeros((OUTCOMES, FEATURES), device=features.device, requires_grad=True)
    bias = torch.zeros((*supported.shape, OUTCOMES), device=features.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=35, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        logits = outcome_logits(features, incumbent, proposed, weight, bias)
        loss = (mass * F.cross_entropy(logits, outcome, reduction="none")).sum()
        loss = loss + .001 * weight.square().mean() + .02 * bias.square().mean()
        loss.backward()
        return loss

    optimizer.step(objective)
    if not weight.isfinite().all() or not bias.isfinite().all():
        raise ValueError("The three-outcome proposal calibration produced nonfinite parameters.")
    return {"weight": weight.detach().cpu(), "bias": bias.detach().cpu(), "supported": supported.cpu()}, {
        "outcome_order": ("repair", "harm", "neither"), "population_counts": counts.tolist(),
        "sampled_counts": outcome.bincount(minlength=OUTCOMES).tolist(),
    }


def select_outcomes(primary, incumbent, candidates, shared, features, table, amount):
    if amount == 0.:
        return primary
    probs = outcome_logits(features, incumbent[:, None], candidates, table["weight"], table["bias"]).softmax(dim=-1)
    expected_gain = probs[..., 0] - probs[..., 1]
    allowed = shared & table["supported"][incumbent[:, None], candidates]
    gain, position = expected_gain.masked_fill(~allowed, -torch.inf).max(1, keepdim=True)
    chosen = candidates.gather(1, position)
    original = primary.float().gather(1, chosen)
    changed = torch.where(gain > (1. - amount) / 4., primary.float().amax(1, keepdim=True) + 1., original)
    return primary.float().scatter(1, chosen, changed)


class SemanticCandidateOutcomeRadFlow(SemanticCandidateExpansionRadFlow):
    def forward(self, raw, dataset=None):
        if dataset is None or self.amounts[dataset] == 0.:
            return self.base(raw, dataset)
        corrected, primary, *candidates = expansion_inputs(self.base, raw, dataset)
        return corrected, select_outcomes(primary, *candidates, self.tables[dataset], self.amounts[dataset])
