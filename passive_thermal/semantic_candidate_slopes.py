"""Partially pool candidate margin responses around the frozen outcome calibrator."""

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_candidate_expansion import FEATURES, expansion_inputs
from .semantic_candidate_outcomes import OUTCOMES, outcome_logits
from .semantic_candidate_risk import SemanticCandidateRiskRadFlow, select_risk_bounded


def slope_logits(features, incumbent, proposed, slopes, centers):
    centered = features.float() - centers[incumbent, proposed]
    return (slopes[incumbent, proposed] * centered.unsqueeze(-2)).sum(dim=-1)


def fit_slopes(source_samples, table, minimum_sources, penalty):
    classes = len(table["supported"])
    device = source_samples[0][0][0].device
    source_mass = torch.zeros((classes, classes), device=device, dtype=torch.long)
    samples = []
    for views in source_samples:
        pairs = torch.cat([row[0] * classes + row[1] for row in views])
        source_mass.view(-1)[pairs.unique()] += 1
        samples.extend(views)
    columns = tuple(zip(*samples, strict=True))
    incumbent, proposed, features, outcome, mass = (torch.cat(values) for values in columns[:5])
    allowed = source_mass >= minimum_sources
    chosen = allowed[incumbent, proposed]
    incumbent, proposed = incumbent[chosen], proposed[chosen]
    features, outcome, mass = features[chosen].float(), outcome[chosen], mass[chosen]
    if not len(outcome):
        raise ValueError("No proposal pair has independent source support for a slope correction.")
    mass = (mass / mass.sum()).float()
    pair = incumbent * classes + proposed
    pair_mass = mass.new_zeros(classes ** 2).index_add_(0, pair, mass)
    centers = features.new_zeros(classes ** 2, FEATURES)
    centers.index_add_(0, pair, features * mass[:, None])
    centers = (centers / pair_mass.clamp_min(1.e-12)[:, None]).reshape(classes, classes, FEATURES)
    slopes = centers.new_zeros(classes, classes, OUTCOMES, FEATURES, requires_grad=True)
    raw = outcome_logits(features, incumbent, proposed, table["weight"].to(device), table["bias"].to(device))
    initial = (mass * F.cross_entropy(raw, outcome, reduction="none")).sum().item()
    strength = pair_mass.sqrt().reshape(classes, classes)
    opt = torch.optim.LBFGS([slopes], max_iter=35, line_search_fn="strong_wolfe")

    def loss():
        return (mass * F.cross_entropy(raw + slope_logits(features, incumbent, proposed, slopes, centers),
                                       outcome, reduction="none")).sum()

    def objective():
        opt.zero_grad()
        value = loss() + penalty * (strength * slopes.square().mean(dim=(-2, -1))).sum()
        value.backward()
        return value

    opt.step(objective)
    with torch.no_grad():
        final = loss().item()
        if not slopes.isfinite().all() or final > initial + 1.e-7:
            raise ValueError("Pair-specific calibration failed the weighted likelihood check.")
    data = {"slopes": slopes.detach().cpu(), "centers": centers.cpu()}
    return data, {"source_counts": source_mass.tolist(), "sample_count": len(outcome),
                  "initial_log_loss": initial, "adapted_log_loss": final,
                  "supported_pairs": int(allowed.sum())}


def select_slopes(primary, incumbent, candidates, shared, features, table, amount, limit, effects, level):
    if amount == 0. or level == 0.:
        return select_risk_bounded(primary, incumbent, candidates, shared, features, table, amount, limit)
    baseline = outcome_logits(features, incumbent[:, None], candidates, table["weight"], table["bias"])
    residual = slope_logits(features, incumbent[:, None], candidates, effects["slopes"], effects["centers"])
    probs = (baseline + level * residual).softmax(dim=-1)
    gain = (probs * table["utility"][incumbent[:, None], candidates]).sum(-1)
    permitted = shared & table["supported"][incumbent[:, None], candidates] & (probs[..., 1] - probs[..., 0] <= limit)
    eligible_gain, position = gain.masked_fill(~permitted, -torch.inf).max(1, keepdim=True)
    chosen = candidates.gather(1, position)
    current = primary.float().gather(1, chosen)
    proposal = torch.where(eligible_gain > (1. - amount) / 4., primary.float().amax(1, keepdim=True) + 1., current)
    return primary.float().scatter(1, chosen, proposal)


class SemanticCandidateSlopesRadFlow(SemanticCandidateRiskRadFlow):
    def __init__(self, base, tables, amounts, limits, calibration):
        super().__init__(base, tables, amounts, limits)
        self.levels = calibration["levels"]
        self.effects = nn.ModuleDict({name: nn.ParameterDict({k: nn.Parameter(v, requires_grad=False)
                                                              for k, v in value.items()})
                                      for name, value in calibration["effects"].items()})

    def forward(self, raw, dataset=None):
        if dataset is None or self.levels[dataset] == 0. or self.amounts[dataset] == 0.:
            return super().forward(raw, dataset)
        corrected, primary, *candidates = expansion_inputs(self.base, raw, dataset)
        scores = select_slopes(primary, *candidates, self.tables[dataset], self.amounts[dataset], self.limits[dataset],
                               self.effects[dataset], self.levels[dataset])
        return corrected, scores
