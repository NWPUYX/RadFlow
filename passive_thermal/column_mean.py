"""Recover the clean column level with row-varying geometric evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from .column_crossfit import crossfit_delta, independent_side_proposals
from .column_graph import RelativeOffsets
from .gain_eval import reference_masks


def box_columns(value, radius):
    return F.avg_pool2d(F.pad(value, (radius, radius, 0, 0), mode='reflect'),
                        (1, 2 * radius + 1), stride=1)


def protected_frame(observed, bias, floor_dn):
    offset = (bias - observed).mean(-2, keepdim=True).abs()
    return offset.median(-1, keepdim=True).values * 255 >= floor_dn


def image_block(source, target, dilation=1):
    return nn.Sequential(nn.Conv2d(source, target, 3, dilation=dilation, padding=dilation), nn.GELU(),
                         nn.Conv2d(target, target, 3, padding=1), nn.GELU())


def independent_sides(image, radius):
    width = image.shape[-1]
    padded = F.pad(image, (radius, radius, 0, 0), mode='reflect')
    left = F.avg_pool2d(padded[..., :width+radius-1], (1, radius), stride=1)
    right = F.avg_pool2d(padded[..., radius+1:], (1, radius), stride=1)
    return left, right


def aligned_reference_features(image):
    """Weight neighbor levels by column-centered local texture agreement."""
    center = image - image.mean(-2, keepdim=True)
    usability = ((image > 0) & (image < 1)).to(image.dtype)
    features = []
    for radius in (2, 5, 12):
        left, right = independent_sides(image, radius)
        adjacent = torch.cat((left, right), dim=1)
        mismatch = (center - (adjacent-adjacent.mean(-2, keepdim=True))).abs()
        support = F.avg_pool2d(mismatch, (9, 1), stride=1, padding=(4, 0))
        weights = (-support * 70).softmax(dim=1)
        reference = (adjacent * weights).sum(dim=1, keepdim=True)
        residual = (image-reference) * usability * 10
        features.extend((residual.mean(-2), residual.abs().mean(-2), (left-right).abs().mean(-2)*10,
                         (weights[:, :1]-weights[:, 1:]).abs().mean(-2)))
    return features


class ColumnCenteredScene(nn.Module):
    def __init__(self, width, native_detail=False):
        super().__init__()
        self.local = image_block(8, width)
        self.context = image_block(width, width, dilation=2)
        self.wide = image_block(width, width, dilation=3)
        self.mix = image_block(2 * width, width)
        self.output = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.detail = None
        if native_detail:
            self.detail = nn.Sequential(nn.Conv2d(16, 12, 3, padding=1), nn.GELU(),
                                        nn.Conv2d(12, 1, 3, padding=1))
            self.detail_embedding = nn.Conv2d(width, 8, 1)
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)

    def forward(self, observed, bias, dc):
        level = dc.mean(-2, keepdim=True)
        vertical_detail = dc - level
        features = torch.cat((observed, bias.clamp(0, 1), dc.clamp(0, 1), vertical_detail * 4,
                              (dc - box_columns(dc, 2)) * 8, (observed <= 0), (observed >= 1),
                              F.pad(dc.diff(dim=-2), (0, 0, 1, 0)) * 12), dim=1)
        sampled = F.avg_pool2d(features, (2, 1), stride=(2, 1))
        local = self.local(sampled)
        context = F.avg_pool2d(local, 2, stride=2)
        context = self.context(context)
        wide = self.wide(F.avg_pool2d(context, 2, stride=2))
        context = context + F.interpolate(wide, size=context.shape[-2:], mode='bilinear', align_corners=False)
        mixed = self.mix(torch.cat((local, F.interpolate(context, size=local.shape[-2:], mode='bilinear',
                                                          align_corners=False)), dim=1))
        output = .16 * self.output(mixed).tanh()
        output = F.interpolate(output, size=dc.shape[-2:], mode='bilinear', align_corners=False)
        if self.detail is not None:
            detail = F.interpolate(self.detail_embedding(mixed), size=dc.shape[-2:], mode='bilinear',
                                   align_corners=False)
            output = output + .07 * self.detail(torch.cat((features, detail), dim=1)).tanh()
        return output


class SceneTrust(nn.Module):
    """Estimate where the two-dimensional proposal has useful support."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(image_block(9, 16), image_block(16, 16, dilation=2), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 1.4)

    def forward(self, observed, bias, dc, proposed):
        dc_detail = dc - dc.mean(-2, keepdim=True)
        features = torch.cat((observed, bias.clamp(0,1), dc.clamp(0,1), proposed*10, proposed.abs()*10,
                              dc_detail*4, (dc-box_columns(dc, 2))*12, observed <= 0, observed >= 1), dim=1)
        pooled = F.avg_pool2d(features, (2,1), stride=(2,1))
        map_small = self.net(pooled).sigmoid()
        return F.interpolate(map_small, size=dc.shape[-2:], mode='bilinear', align_corners=False)


class ColumnLevel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        width = cfg['width']
        self.mode = cfg['evidence']
        self.row_net = None
        channels = 52
        if self.mode in ('geometry', 'censored', 'decompose'):
            self.row_net = nn.Sequential(nn.Conv2d(9, 24, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(24, 24, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(24, 16, (3, 5), padding=(1, 2)), nn.GELU())
            channels += 32
        if cfg.get('aligned_reference'):
            channels += 12
        self.context = nn.ModuleList(nn.Sequential(nn.Conv1d(width, width, 5, dilation=d, padding=2*d),
                                                   nn.GELU(), nn.Conv1d(width, width, 1))
                                     for d in cfg['dilations'])
        self.embed = nn.Conv1d(channels, width, 1)
        self.predict = nn.Conv1d(width, 1, 1)
        self.global_level = None
        if cfg.get('global_level'):
            self.global_level = nn.Sequential(nn.Linear(2*width+4, width), nn.GELU(), nn.Linear(width, 1))
            nn.init.zeros_(self.global_level[-1].weight)
            nn.init.zeros_(self.global_level[-1].bias)
        self.scene = (ColumnCenteredScene(cfg.get('scene_width', 24), cfg.get('native_detail', False))
                      if self.mode == 'decompose' else None)
        self.contrast = nn.Conv1d(width, 1, 1) if self.scene is not None and cfg.get('factorized_scene') else None
        self.trust = SceneTrust() if self.scene is not None and cfg.get('learned_scene_trust') else None
        nn.init.zeros_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)
        if self.contrast is not None:
            nn.init.zeros_(self.contrast.weight)
            nn.init.zeros_(self.contrast.bias)

    def features(self, observed, bias):
        raw_mean = observed.mean(-2, keepdim=True)
        base_mean = bias.mean(-2, keepdim=True)
        anchor = (raw_mean - base_mean) * 8
        as_profile = lambda tensor: tensor.squeeze(-2)
        saturation = (observed <= 0).to(observed.dtype), (observed >= 1).to(observed.dtype)
        features = [as_profile(x) for x in (raw_mean, base_mean, anchor, (raw_mean - box_columns(raw_mean, 3))*8)]
        centered = bias - base_mean
        adjusted = bias.clamp(0, 1)
        smoothed = [box_columns(adjusted, radius) for radius in (1, 3, 8)]
        near, mid, far = [adjusted - value for value in smoothed]
        vertical = F.pad(adjusted.diff(dim=-2), (0, 0, 1, 0))
        pack = torch.cat((near*12, mid*12, far*12, near.abs()*12, mid.abs()*12, far.abs()*12,
                          vertical.abs()*16, centered.square()*8, *saturation, adjusted, observed), dim=1)
        features.extend(chunk.mean(-2) for chunk in pack.tensor_split(4, dim=-2))
        if self.cfg.get('aligned_reference'):
            features.extend(aligned_reference_features(adjusted))
        if self.row_net is not None:
            # Column-centered intensity and vertical differences carry geometry with little direct additive shift.
            profile = torch.cat((centered*4, vertical*16, near*10, mid*10, far*10,
                                 *saturation, adjusted, anchor.expand_as(observed)), dim=1)
            profile = F.avg_pool2d(profile, (self.cfg['row_stride'], 1), stride=(self.cfg['row_stride'], 1))
            latent = self.row_net(profile)
            features.extend((latent.mean(-2), latent.amax(-2)))
        return torch.cat(features, dim=1)

    def components(self, observed, bias):
        hidden = self.embed(self.features(observed, bias))
        for block in self.context:
            hidden = hidden + block(hidden)
        delta = self.cfg['delta_cap_dn'] / 255 * self.predict(hidden).tanh().unsqueeze(-2)
        if self.global_level is not None:
            hidden_summary = torch.cat((hidden.mean(-1), hidden.std(-1, unbiased=False)), dim=1)
            photometric = torch.cat((observed, bias, observed <= 0, observed >= 1), dim=1).mean((2,3))
            frame_level = self.global_level(torch.cat((hidden_summary, photometric), dim=1)).tanh()
            frame_level = self.cfg['global_cap_dn'] / 255 * frame_level[:, :, None, None]
            delta = delta - delta.mean(-1, keepdim=True) + frame_level
        corrected = bias - delta
        dc = corrected
        if self.scene is not None:
            ac = self.scene(observed, bias, corrected)
            if not self.cfg.get('unconstrained_scene'):
                ac = ac - ac.mean(-2, keepdim=True)
            if self.contrast is not None:
                gain = .26 * self.contrast(hidden).tanh().unsqueeze(-2)
                centered = dc - dc.mean(-2, keepdim=True)
                contrast_update = centered / (1+gain) - centered
                saturation = ((observed <= 0) | (observed >= 1)).to(observed.dtype)
                neighborhoods = F.max_pool2d(saturation, (7, 5), stride=1, padding=(3, 2))
                freedom = self.cfg['unsaturated_scene_fraction']
                ac = ac * (freedom + (1.-freedom) * neighborhoods)
                ac = contrast_update + ac - ac.mean(-2, keepdim=True)
            if self.trust is not None:
                ac = ac * self.trust(observed, bias, dc, ac)
                ac = ac - ac.mean(-2, keepdim=True)
            corrected = corrected + ac
        elif self.mode == 'censored':
            # A clipped ADC sample bounds the latent value from one side.
            # Neighbor templates can repair a plateau only inside that one-sided bound.
            template = box_columns(corrected.clamp(0, 1), 2)
            upper = corrected.clamp(0, 1)
            proposal = torch.where(observed <= 0, torch.minimum(template, upper),
                                   torch.where(observed >= 1, torch.maximum(template, upper), corrected))
            corrected = torch.lerp(corrected, proposal, self.cfg['censor_blend'])
        return corrected, dc

    def forward(self, observed, bias):
        return self.components(observed, bias)[0]


class RefinedColumnLevel(nn.Module):
    """Apply a second bounded level correction while retaining the frozen scene estimate."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.row_crossfit = cfg.get('row_crossfit')
        if self.row_crossfit is not None:
            settings = {'agreement_dn': 12., 'min_support': .20, 'proposal_agreement_dn': 2.,
                        'min_gain_dn': .07, 'verify': True, 'reference_radius': 2, 'side_slack_dn': 0.,
                        'step_scales': (1.,), 'analytic_mix': 0., 'analytic_cap_dn': 6.}
            self.row_crossfit = {**settings, **self.row_crossfit}
            scales = self.row_crossfit['step_scales']
            if (cfg['evidence'] not in ('profiles', 'geometry')
                    or set(self.row_crossfit) != set(settings)
                    or not 0 < self.row_crossfit['min_support'] <= 1
                    or not 0 < self.row_crossfit['min_gain_dn']
                    or not 0 < self.row_crossfit['agreement_dn']
                    or self.row_crossfit['reference_radius'] not in (2, 3)
                    or not 0 <= self.row_crossfit['side_slack_dn']
                    or not 0 <= self.row_crossfit['analytic_mix'] <= 1
                    or not 0 < self.row_crossfit['analytic_cap_dn']
                    or not scales
                    or any(not 0 < scale <= 1 for scale in scales)
                    or any(a <= b for a, b in zip(scales, scales[1:]))
                    or not 0 <= self.row_crossfit['proposal_agreement_dn']):
                raise ValueError('Invalid row cross-fit settings for the column refiner')
        self.previous = make_column_model(cfg['refine_parent_config']).eval().requires_grad_(False)
        self.level = ColumnLevel(cfg)

    @property
    def scene(self):
        return self.previous.scene

    def train(self, mode=True):
        super().train(mode)
        self.previous.eval()
        return self

    def frozen_components(self, observed, bias):
        with torch.no_grad():
            prior, enabled, prior_level = restore_mean(self.previous, observed, bias)
            prior_level = torch.where(enabled, prior_level, bias)
            protection = self.cfg.get('parent_edge_guard')
            if protection:
                prior, prior_level = self.protect_parent_edges(observed, bias, prior, prior_level, protection)
        return prior, prior_level

    def protect_parent_edges(self, observed, bias, prior, prior_level, protection):
        # Require visible edges in both reconstructions before attenuating an unsupported update.
        threshold = protection['edge_threshold_dn']
        bias_edges = reference_masks(bias.clamp(0, 1), edge_threshold_dn=threshold)['vertical_edge']
        parent_edges = reference_masks(prior.clamp(0, 1), edge_threshold_dn=threshold)['vertical_edge']
        shared = bias_edges & parent_edges
        disagreement_dn = protection.get('gradient_disagreement_dn', 0.)
        if disagreement_dn:
            contrast_change = (prior.clamp(0, 1).diff(dim=-1) - bias.clamp(0, 1).diff(dim=-1)).abs()
            changed_pairs = contrast_change * 255 >= disagreement_dn
            endpoints = F.pad(changed_pairs, (1, 0), value=False) | F.pad(changed_pairs, (0, 1), value=False)
            shared &= endpoints
        persistent = shared.float().mean(-2, keepdim=True) >= protection['edge_row_fraction']
        delta = (bias-prior_level).mean(-2, keepdim=True)
        _, supported = crossfit_delta(observed, bias, (delta, delta), {
            'agreement_dn': protection['side_agreement_dn'], 'min_support': .20,
            'proposal_agreement_dn': 0., 'min_gain_dn': .07,
        })
        ambiguous = persistent & ~supported
        level = torch.where(ambiguous, torch.lerp(prior_level, bias, protection['dc_strength']), prior_level)
        spatial = prior - prior_level
        attenuated = spatial * (1 - (shared & ambiguous).to(spatial.dtype) * protection['ac_strength'])
        centered = attenuated - attenuated.mean(-2, keepdim=True)
        protected = torch.where(ambiguous, level + centered, prior)
        local_strength = protection.get('edge_local_strength', 0.)
        if local_strength:
            local = (bias-protected) * (shared & ambiguous).to(protected.dtype) * local_strength
            protected = protected + local - local.mean(-2, keepdim=True)
        return protected, level

    def components(self, observed, bias):
        prior, prior_level = self.frozen_components(observed, bias)
        if self.row_crossfit is not None:
            return self.crossfit_components(observed, prior, prior_level, verify=self.row_crossfit['verify'])
        level, _ = self.level.components(observed, prior_level)
        return prior + (level - prior_level), level

    def crossfit_variant(self, observed, bias, *, verify):
        prior, prior_level = self.frozen_components(observed, bias)
        return self.crossfit_components(observed, prior, prior_level, verify=verify)

    def half_deltas(self, observed, prior_level):
        if observed.shape[-2] < 2*self.cfg.get('row_stride', 1):
            zero = torch.zeros_like(prior_level[..., :1, :])
            return zero, zero
        blocks = zip(observed.chunk(2, dim=-2), prior_level.chunk(2, dim=-2), strict=True)
        deltas = []
        for measurements, original in blocks:
            _, refined_level = self.level.components(measurements, original)
            deltas.append((original-refined_level).mean(-2, keepdim=True))
        return tuple(deltas)

    def training_estimate(self, observed, bias):
        prior, prior_level = self.frozen_components(observed, bias)
        evidence = prior if self.cfg.get('refiner_scene_evidence') else prior_level
        top, bottom = self.half_deltas(observed, evidence)
        return prior - (top+bottom)*.5, ((top-bottom)*.5).square().mean()

    def crossfit_components(self, observed, prior, prior_level, *, verify):
        evidence = prior if self.cfg.get('refiner_scene_evidence') else prior_level
        deltas = self.half_deltas(observed, evidence)
        mix = self.row_crossfit['analytic_mix']
        if not self.training and mix:
            analytic = independent_side_proposals(observed, prior, self.row_crossfit)
            deltas = tuple(torch.where(proposal.isfinite(), torch.lerp(learned, proposal, mix), learned)
                           for learned, proposal in zip(deltas, analytic, strict=True))
        if self.training or not verify:
            delta = (deltas[0]+deltas[1])*.5
            return prior - delta, prior_level - delta
        delta, accepted = crossfit_delta(observed, prior, deltas, self.row_crossfit)
        return (torch.where(accepted, prior-delta, prior),
                torch.where(accepted, prior_level-delta, prior_level))

    def forward(self, observed, bias):
        return self.components(observed, bias)[0]


class GraphRefinedColumnLevel(nn.Module):
    """Preserve the frozen RF10 output and update only supported column DC."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.previous = make_column_model(cfg['refine_parent_config']).eval().requires_grad_(False)
        self.graph = RelativeOffsets(cfg['graph_refine'])

    @property
    def scene(self):
        return self.previous.scene

    def train(self, mode=True):
        super().train(mode)
        self.previous.eval()
        return self

    def estimate(self, observed, bias, target=None):
        return self.estimate_with_support(observed, bias, target)[:3]

    def estimate_with_support(self, observed, bias, target=None):
        """Expose the exact RF11 intervention support to a subsequent frozen refiner."""
        with torch.no_grad():
            prior, enabled, level = restore_mean(self.previous, observed, bias)
            level = torch.where(enabled, level, bias)
            settings = self.cfg['graph_refine']
            protected = reference_masks(prior.clamp(0, 1), edge_threshold_dn=settings['edge_dn'])['vertical_edge']
            protected |= reference_masks(bias.clamp(0, 1), edge_threshold_dn=settings['edge_dn'])['vertical_edge']
            taper = None
            if settings.get('row_protection'):
                free = 1-F.max_pool2d(protected.to(prior.dtype), (5,3), stride=1, padding=(2,1))
                free = free * F.avg_pool2d(free, (9,1), stride=1, padding=(4,0), count_include_pad=False)
                fraction = free.mean(-2, keepdim=True)
                cap = torch.where(fraction >= .25, fraction * settings['cap_dn'], 0.)
                taper = free / fraction.clamp_min(.25)
                support = free * (fraction >= .25)
            else:
                columns = protected.float().mean(-2, keepdim=True) >= settings['edge_rows']
                cap = torch.where(columns, settings['edge_cap_dn'], settings['cap_dn']).to(prior.dtype)
                support = (~protected & (cap > 0)).to(prior.dtype)
        cap = cap / 255
        delta, edges, confidences = self.graph(observed, prior, cap)
        if not self.training and settings.get('reflect'):
            mirrored, _, _ = self.graph(observed.flip((-1,)), prior.flip((-1,)), cap.flip((-1,)))
            delta = (delta+mirrored.flip((-1,)))*.5
        delta = delta * settings.get('delta_scale', 1.)
        loss = None
        if target is not None:
            residual = prior-target
            if settings.get('observable_target'):
                response = ((prior > 0) & (prior < 1)).to(prior.dtype)
                if taper is not None:
                    response = response*taper
                energy = response.square().sum(-2, keepdim=True)
                gradient = (response*(prior.clamp(0,1)-target)).sum(-2, keepdim=True)
                linear_offset = gradient / energy.clamp_min(1e-6)
                offset = torch.where(energy >= 4., linear_offset, residual.mean(-2, keepdim=True))
                residual = torch.clamp(offset, -cap, cap)
            loss = self.graph.relative_loss(edges, confidences, residual)
        correction = delta if taper is None else delta*taper
        return prior-correction, level-delta, loss, support, -correction

    def components(self, observed, bias):
        candidate, level, _ = self.estimate(observed, bias)
        return candidate, level

    def forward(self, observed, bias):
        return self.components(observed, bias)[0]


class ColumnLevelAverage(nn.Module):
    """Validation control for combining two independently frozen proposals."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.members = nn.ModuleList(make_column_model(member) for member in cfg['average_members'])

    @property
    def scene(self):
        return next((member.scene for member in self.members if member.scene is not None), None)

    def components(self, observed, bias):
        candidates, levels = [], []
        for model in self.members:
            candidate, enabled, level = restore_mean(model, observed, bias)
            candidates.append(candidate)
            levels.append(torch.where(enabled, level, bias))
        weight = self.cfg['average_weight']
        return torch.lerp(candidates[0], candidates[1], weight), torch.lerp(levels[0], levels[1], weight)


def make_column_model(cfg):
    if cfg.get('average_members'):
        return ColumnLevelAverage(cfg)
    if cfg.get('graph_refine'):
        return GraphRefinedColumnLevel(cfg)
    if cfg.get('row_crossfit') is not None and not cfg.get('refine_parent_config'):
        raise ValueError('Row cross-fit requires a frozen parent correction')
    return RefinedColumnLevel(cfg) if cfg.get('refine_parent_config') else ColumnLevel(cfg)


def restore_mean(model, observed, bias, *, gated=True, proposal=None):
    propose = model.components if proposal is None else proposal
    candidate, dc = propose(observed, bias)
    views = model.cfg.get('views', 1)
    intensity_view = model.cfg.get('intensity_view', False)
    average = (views > 1 or intensity_view) and gated
    if average:
        variants, levels = [candidate], [dc]
        transforms = {1: (), 2: ((-1,),), 4: ((-1,), (-2,), (-2, -1))}[views]
        for dims in transforms:
            restored, level = propose(observed.flip(dims), bias.flip(dims))
            variants.append(restored.flip(dims))
            levels.append(level.flip(dims))
        if intensity_view:
            restored, level = propose(1-observed, 1-bias)
            variants.append(1-restored)
            levels.append(1-level)
        predictions = torch.stack(variants)
        candidate = predictions.mean(0)
        dc = torch.stack(levels).mean(0)
        disagreement = model.cfg.get('disagreement_dn', 0.)
        if disagreement:
            spread = predictions.std(0, unbiased=False).square().mean(-2, keepdim=True).sqrt() * 255
            scale = torch.where(spread > disagreement, model.cfg['uncertain_scale'], 1.)
            candidate = bias + scale * (candidate-bias)
            dc = bias + scale * (dc-bias)
    strength = model.cfg.get('global_scale', 1.)
    if gated and strength != 1.:
        candidate = torch.lerp(bias, candidate, strength)
        dc = torch.lerp(bias, dc, strength)
    scene_strength = model.cfg.get('scene_strength', 1.)
    if gated and scene_strength != 1.:
        candidate = torch.lerp(dc, candidate, scene_strength)
    edge_protection = model.cfg.get('scene_edge_protection', 0.)
    if gated and edge_protection:
        features = reference_masks(dc.clamp(0,1))['vertical_edge']
        core = features & reference_masks(bias.clamp(0,1))['vertical_edge']
        correction = (candidate - dc) * (1 - edge_protection * core.to(dc.dtype))
        candidate = dc + correction - correction.mean(-2, keepdim=True)
    enabled = protected_frame(observed, bias, model.cfg['frame_floor_dn'])
    enabled = enabled.expand_as(bias[:, :, :1, :])
    if model.scene is not None and not model.cfg.get('unconstrained_scene'):
        if not model.training:
            if (candidate - dc).mean(-2).abs().amax() > 2e-7:
                raise RuntimeError('RF09 scene component changed the column level')
    return (torch.where(enabled, candidate, bias) if gated else candidate), enabled, dc
