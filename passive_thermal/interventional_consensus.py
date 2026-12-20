"""Compare scene stability across reversible views and known stripe perturbations."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .joint_affine import project_affine_candidate


REFLECTIONS = {'horizontal': (-1,), 'vertical': (-2,), 'both': (-2, -1)}
SPECIALIST_LEVELS = frozenset((
    'learned_level_specialist','learned_level_reference','learned_level_conserve','learned_level_halfconserve',
    'learned_level_native_horizontal','learned_level_native_horizontal_half',
    'learned_level_scene_offset','learned_level_scene_affine','learned_level_context_off',
    'learned_level_vertical_off','learned_level_vertical_range','learned_level_screen_off',
))
COLUMN_MOMENT_BANDS = {
    'learned_column_moment':'full',
    'learned_column_moment_long':'long',
    'learned_column_moment_short':'short',
    'learned_column_moment_short_exact':'short_exact',
    'learned_column_moment_short_bounded':'short_bounded',
    'learned_column_moment_short_ssim':'short_exact',
    'learned_column_moment_short_boundary':'short_exact',
    'learned_column_moment_short_certified':'short_exact',
    'learned_column_moment_short_loose':'short_exact',
    'learned_column_moment_short_contrast':'short_exact',
    'learned_column_moment_short_paired':'short_exact',
    'learned_column_moment_short_paired_certified':'short_exact',
    'learned_column_moment_short_paired_contrast':'short_exact',
    'learned_column_moment_replicated':'full',
    'learned_column_moment_replicated_long':'long',
    'learned_column_moment_sensor':'full',
}
SENSOR_COLUMN_PROFILES = {
    'native_column_long':'raw',
    'readout_column_long':'decoded',
    'consensus_column_long':'consensus',
}


def minimum_mse_choices(candidates, clean):
    """Development oracle over already guarded candidates, by frame and by column."""
    error = (candidates.clamp(0, 1) - clean).square()
    column_choice = error.sum(-2, keepdim=True).argmin(dim=0, keepdim=True)
    frame_choice = error.sum((-2, -1), keepdim=True).argmin(dim=0, keepdim=True)
    return tuple((candidates.gather(0, choice.expand(1, *candidates.shape[1:])).squeeze(0), choice)
                 for choice in (frame_choice, column_choice))


class ReflectionColumnSelector(nn.Module):
    """Mix identity and three guarded level proposals with observable column cues."""

    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.Conv1d(39, width, 1), nn.GELU(),
                                     nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(width, 4, 1))
        nn.init.zeros_(self.network[-1].weight)
        with torch.no_grad():
            self.network[-1].bias.copy_(torch.tensor([2., 0., 0., 0.]))

    def forward(self, features, shifts):
        weights = self.network(features).softmax(dim=1)
        return (weights[:, 1:] * shifts).sum(dim=1, keepdim=True)


class InterventionalConsensus(nn.Module):
    def __init__(self, cfg, baseline, bias_model, option):
        super().__init__()
        self.cfg = cfg
        self.baseline = baseline.eval().requires_grad_(False)
        self.bias_model = bias_model.eval().requires_grad_(False)
        self.baseline_option = option
        if cfg.get('reflection_selector'):
            self.selector = ReflectionColumnSelector(cfg['selector_width']).to(cfg['device'])
        if cfg.get('stress_affine_calibration'):
            self.calibration_gain = deepcopy(baseline.baseline.native_gain).requires_grad_(True)
            self.calibration_offset = deepcopy(baseline.offset_model).requires_grad_(True)
        if cfg.get('blind_context_calibration'):
            from .blind_context import BlindContextReference

            self.blind_context = BlindContextReference(cfg['blind_context_width'],
                                                        invariant_geometry=cfg.get('invariant_geometry',False)).to(cfg['device'])
        if cfg.get('projected_student'):
            from .context_residual import ContextResidual

            self.student = ContextResidual(cfg,nn.Identity(),{})
        if cfg.get('gradient_student'):
            from .gradient_reconciliation import HorizontalGuidance

            self.gradient_student = HorizontalGuidance(cfg['gradient_width'],
                                                       column_guidance=cfg.get('column_guidance',False)).to(cfg['device'])
            if cfg.get('high_gain_specialist'):
                self.gradient_reference = deepcopy(self.gradient_student).eval().requires_grad_(False)
            if cfg.get('calibrated_specialist'):
                self.gain_specialist = deepcopy(self.baseline.baseline.native_gain).requires_grad_(True)
            if cfg.get('calibrated_center'):
                self.offset_specialist = deepcopy(self.baseline.offset_model).requires_grad_(True)
            if cfg.get('axial_calibration'):
                from .axial_calibration import AxialCalibration

                self.axial_readout = AxialCalibration(cfg['axial_width'],cfg['axial_bands']).to(cfg['device'])
                self.gain_specialist.requires_grad_(False)
                self.offset_specialist.requires_grad_(False)
            if any(cfg.get(key) for key in ('gradient_scene_context','gradient_vertical_residual',
                                            'gradient_screen','gradient_column_moment')):
                self.gradient_student.requires_grad_(False)
                for name in ('gain_specialist','offset_specialist','axial_readout'):
                    if hasattr(self,name):
                        getattr(self,name).requires_grad_(False)
                if cfg.get('gradient_scene_context'):
                    self.gradient_student.enable_scene_context(cfg['gradient_width'])
                if cfg.get('gradient_vertical_residual'):
                    self.gradient_student.enable_vertical_residual(cfg['gradient_width'])
                self.gradient_student.to(cfg['device'])
            if cfg.get('gradient_screen'):
                from .gradient_reconciliation import SpatialScreenAdapter

                self.screen_adapter = SpatialScreenAdapter(cfg['gradient_width']).to(cfg['device'])
            if cfg.get('gradient_column_moment'):
                from .column_moment import ColumnMomentHead

                self.column_moment = ColumnMomentHead(cfg['gradient_width'],
                                                      paired_probes=cfg.get('column_moment_paired_probes',False)).to(cfg['device'])
        if cfg.get('clean_scene_prior'):
            from .clean_scene_prior import CleanScenePrior

            self.scene_prior = CleanScenePrior(cfg['prior_width']).to(cfg['device'])

    def train(self, mode=True):
        super().train(mode)
        self.baseline.eval()
        self.bias_model.eval()
        if self.cfg.get('high_gain_specialist'):
            self.gradient_reference.eval()
        if self.cfg.get('axial_calibration'):
            self.gain_specialist.eval()
            self.offset_specialist.eval()
        return self

    @torch.no_grad()
    def prepared(self, observed, bias):
        prior, enabled, support = self.baseline.prepared(observed, bias)
        result = self.baseline(observed, bias, prior, support, **self.baseline_option)
        return result, enabled, support

    def restore_view(self, observed):
        bias = self.bias_model(observed)[0]
        return self.prepared(observed, bias)[0].clamp(0, 1)

    def reflected_view(self, observed, axes):
        return self.restore_view(observed.flip(axes)).flip(axes)

    @torch.no_grad()
    def selector_inputs(self, observed, prior, support):
        base = prior.clamp(0, 1)
        cap = self.cfg['cap_dn'] / 255.
        updates = torch.cat([self.reflected_view(observed, axes) - base for axes in REFLECTIONS.values()], dim=1)
        mass = support.sum(dim=-2)
        count = mass.clamp_min(1)
        lower = -((base.clamp(max=cap) * support).sum(dim=-2) / count)
        upper = (((1-base).clamp(max=cap) * support).sum(dim=-2) / count)
        shifts = ((updates * support).sum(dim=-2) / count).clamp(min=lower, max=upper)
        adjacent = F.pad(base, (1, 1, 0, 0), mode='replicate')
        left, right = adjacent[..., :-2], adjacent[..., 2:]
        observed_cues = torch.cat((updates / cap, (observed-base) * 10,
                                   (base - (left+right) * .5) * 10, (left-right).abs() * 5,
                                   base * 2 - 1, support, (observed <= 1/255) | (observed >= 254/255)), dim=1)
        bands = [band.mean(dim=-2) for band in observed_cues.tensor_split(4, dim=-2)]
        return torch.cat((shifts / cap, *bands), dim=1), shifts, mass

    def calibrated_readout(self, observed, prior, support):
        base = prior.clamp(0, 1)
        valid = (observed > 1/255) & (observed < 254/255)
        gain = self.calibration_gain(observed, base)
        decoded = (observed + .5/255) / gain
        residual = decoded - base
        offset = residual.masked_fill(~valid, float('nan')).nanmedian(dim=-2, keepdim=True).values.nan_to_num()
        active = support & valid & (valid.float().mean(dim=-2, keepdim=True) >= .25)
        refined = self.calibration_offset(residual, base, gain, offset, active)
        return decoded - refined, gain, refined, active

    def gain_proposal(self, observed, prior, kind):
        from .registered_columns import registered_column_gain

        gain = self.baseline.baseline.native_gain(observed, prior)
        if kind == 'prior_gain_detail':
            return gain, torch.zeros_like(gain,dtype=torch.bool)
        row_shifts = (-3,-1,0,1,3) if kind == 'registered_gain_detail' else (0,)
        return registered_column_gain(observed, gain, row_shifts)

    def affine_graph_proposal(self, observed, prior, support, kind):
        from .registered_columns import registered_offset_update

        base = prior.clamp(0,1)
        gain_kind = 'registered_gain_detail' if kind == 'graph_registered_affine' else 'prior_gain_detail'
        gain,_ = self.gain_proposal(observed,base,gain_kind)
        decoded,offset,active = self.baseline.estimate_affine(observed,base,support,column_gain=gain)
        linked = torch.zeros_like(offset,dtype=torch.bool)
        if kind != 'graph_frozen_affine':
            shifts = (0,) if kind == 'graph_same_row_affine' else (-3,-1,0,1,3)
            update,linked = registered_offset_update(observed,decoded,base,offset,shifts,self.cfg['cap_dn']/255.)
            offset = offset+update
        return decoded-offset,gain,offset,active,linked

    def gradient_reconstruction(self, observed, bias, prior, support, strength, *, learned, readout=None,
                                use_level=False, reference=False, fields=None, native_horizontal=0.,
                                scene_fit=None, use_context=True, fixed_point_at=None, use_vertical=True,
                                local_vertical_limits=False, use_screen=True):
        from .gradient_reconciliation import reconcile_native_gradients

        base, cap = prior.clamp(0,1), self.cfg['cap_dn']/255.
        if readout is None:
            if self.cfg.get('calibrated_specialist') and not reference:
                decoded,gain,active = self.specialist_readout(observed,base,support)
            else:
                with torch.no_grad():
                    decoded,gain,_,active,_ = self.affine_graph_proposal(observed,prior,support,'graph_frozen_affine')
        else:
            decoded,gain,active = readout
        target,vertical = None,None
        guidance = self.gradient_reference if reference else self.gradient_student
        if use_level:
            vertical_enabled = use_vertical and fields is None and not reference and self.cfg.get('gradient_vertical_residual',False)
            predicted = fields if fields is not None else guidance(observed,base,decoded,bias,support,cap,
                                      with_level=True,use_context=use_context,with_vertical=vertical_enabled)
            target,level = predicted[:2]
            if vertical_enabled:
                vertical = predicted[2]
        elif learned:
            target = guidance(observed,base,decoded,bias,support,cap)
        if scene_fit is not None:
            from .scene_affine_fit import fit_scene_affine

            decoded,gain = fit_scene_affine(decoded,gain,base,target,active,fit_gain=scene_fit == 'affine')
        data = project_affine_candidate(decoded,prior,active,.25,cap,'joint_full').clamp(0,1)
        if use_level:
            level_data = project_affine_candidate(base+level,prior,active,1.,cap,'joint_level').clamp(0,1)
            data = project_affine_candidate(data+level_data-base,prior,support,1.,cap,'joint_full').clamp(0,1)
        if use_screen and not reference and self.cfg.get('gradient_screen'):
            data = self.screen_adapter(observed,base,decoded,bias,support,data,cap)
        if native_horizontal:
            from .gradient_reconciliation import reconcile_horizontal_observations

            target = reconcile_horizontal_observations(observed,base,gain,support,target,cap,native_horizontal)
        solved = reconcile_native_gradients(observed,base,support,gain,data,cap,horizontal=.85,interface=True,
                                            horizontal_target=target,fixed_point_at=fixed_point_at,
                                            vertical_adjustment=vertical,local_vertical_limits=local_vertical_limits)
        if fixed_point_at is None:
            update = solved
        else:
            update,residual = solved
            target = (target,residual)
        result = project_affine_candidate(base+update,prior,support,strength,cap,'joint_full')
        return result,target

    def specialist_readout(self, observed, prior, support):
        gain = self.gain_specialist(observed,prior)
        decoded,offset,active = self.baseline.estimate_affine(observed,prior,support,column_gain=gain,
                                                              offset_calibrator=getattr(self,'offset_specialist',None))
        if self.cfg.get('axial_calibration'):
            log_gain,center_step = self.axial_readout(observed,prior,gain,offset,active)
            count = active.sum(dim=-2,keepdim=True)
            pivot = (prior*active).sum(dim=-2,keepdim=True)/count.clamp_min(1)
            center = gain*(pivot+offset)+center_step
            adjusted_gain = gain*log_gain.exp()
            scene = (observed+.5/255-center)/adjusted_gain+pivot
            return scene,adjusted_gain,active
        return decoded-offset,gain,active

    def fuse_specialist(self, prior, support, fixed, specialist, blend, kind):
        output = torch.where(support,torch.lerp(fixed,specialist,blend),prior)
        if kind in ('learned_level_conserve','learned_level_halfconserve'):
            from .spatial_limits import preserve_column_levels

            fraction = .5 if kind == 'learned_level_halfconserve' else 0.
            return preserve_column_levels(output,fixed,prior.clamp(0,1),support,self.cfg['cap_dn']/255.,fraction)
        return output

    def reconstruct_with_scene_prior(self, observed, prior, support, strength, kind):
        from .gradient_reconciliation import reconcile_native_gradients

        base,cap = prior.clamp(0,1),self.cfg['cap_dn']/255.
        pixel_dn,column_dn = self.cfg['prior_eval_sigmas']
        if kind == 'prior_direct':
            proposed = self.scene_prior(base,pixel_dn,column_dn)
            return project_affine_candidate(proposed,prior,support,strength,cap,'joint_full')
        decoded,gain,_,active,_ = self.affine_graph_proposal(observed,prior,support,'graph_frozen_affine')
        measured = project_affine_candidate(decoded,prior,active,.25,cap,'joint_full').clamp(0,1)
        iterate = base
        for _ in range(self.cfg['prior_steps'] if kind == 'prior_native' else 1):
            data = measured
            if kind == 'prior_native':
                proposed = self.scene_prior(iterate,pixel_dn,column_dn).clamp(0,1)
                data = torch.lerp(measured,proposed,.55)
            update = reconcile_native_gradients(observed,base,support,gain,data,cap,horizontal=.45,interface=True)
            iterate = project_affine_candidate(base+update,prior,support,1.,cap,'joint_full').clamp(0,1)
        return project_affine_candidate(iterate,prior,support,strength,cap,'joint_full')

    def forward(self, observed, bias, prior, support, strength, kind='reflections'):
        if strength == 0 or not support.any():
            return prior
        base = prior.clamp(0, 1)
        cap = self.cfg['cap_dn']/255.
        if kind in COLUMN_MOMENT_BANDS:
            from .column_moment import apply_column_moment

            anchor = self(observed,bias,prior,support,.5,'learned_level_conserve')
            gate = kind.rsplit('_',1)[-1]
            if gate in ('certified','loose','contrast'):
                from .sensor_gradient import gain_contrast_evidence, split_gain_statistics

                if gate == 'contrast':
                    coherence = gain_contrast_evidence(observed,base,support)
                else:
                    coherence = split_gain_statistics(observed,base,support)[0]
                start,span = (.028,.020) if gate == 'certified' else (.008,.010)
                strength = strength*((coherence-start)/span).clamp(0,1)
            decoded,_,_ = self.specialist_readout(observed,base,support)
            profile,eligible = self.column_moment(observed,base,anchor,decoded,support,cap,
                                                   require_consensus='replicated' in kind,
                                                   paired_probes='_short_paired' in kind)
            if kind == 'learned_column_moment_sensor':
                from .column_moment import sensor_column_profiles, shared_signed_shift
                from .scene_reference import long_columns

                measured,_,observed_columns = sensor_column_profiles(observed,decoded,anchor,support)
                profile = shared_signed_shift(long_columns(profile),measured)
                eligible = eligible&observed_columns&(profile!=0)
            allocations = {'learned_column_moment_short_ssim':'ssim',
                           'learned_column_moment_short_boundary':'vertical_boundary'}
            return apply_column_moment(anchor,base,support,profile,eligible,cap,strength,COLUMN_MOMENT_BANDS[kind],
                                       allocation=allocations.get(kind,'uniform'))
        if kind in SENSOR_COLUMN_PROFILES:
            from .column_moment import apply_column_moment, sensor_column_profiles, shared_signed_shift

            anchor = self(observed,bias,prior,support,.5,'learned_level_conserve')
            decoded,_,_ = self.specialist_readout(observed,base,support)
            raw,readout,eligible = sensor_column_profiles(observed,decoded,anchor,support)
            agree = shared_signed_shift(raw,readout)
            profile = {'raw':raw,'decoded':readout,'consensus':agree}[SENSOR_COLUMN_PROFILES[kind]]
            return apply_column_moment(anchor,base,support,profile,eligible,cap,strength,'full')
        calibrated = {'calibrated_full':'joint_full','calibrated_levels':'joint_level',
                      'calibrated_details':'joint_centered'}
        if kind in calibrated:
            candidate, _, _, active = self.calibrated_readout(observed, prior, support)
            return project_affine_candidate(candidate, prior, active, strength, cap, calibrated[kind])
        if kind in ('graph_frozen_affine','graph_same_row_affine','graph_registered_offset','graph_registered_affine'):
            candidate,_,_,active,_ = self.affine_graph_proposal(observed,prior,support,kind)
            return project_affine_candidate(candidate,prior,active,strength,cap,'joint_full')
        student_projections = {'student_full':'joint_full','student_levels':'joint_level','student_detail':'joint_centered'}
        if kind in student_projections:
            context, detail = self.student.fields(observed,bias,base,support)
            candidate = base+cap*.5*(context+detail)
            return project_affine_candidate(candidate,prior,support,strength,cap,student_projections[kind])
        screened = {'screened_vertical':(0.,False),'screened_interior':(.45,False),'screened_interface':(.45,True)}
        if kind in screened:
            from .gradient_reconciliation import reconcile_native_gradients

            data = self(observed,bias,prior,support,.5,'student_full').clamp(0,1)
            gain = self.baseline.baseline.native_gain(observed,base)
            horizontal,interface = screened[kind]
            update = reconcile_native_gradients(observed,base,support,gain,data,cap,
                                                horizontal=horizontal,interface=interface)
            return project_affine_candidate(base+update,prior,support,strength,cap,'joint_full')
        if kind in ('learned_horizontal','fixed_horizontal'):
            return self.gradient_reconstruction(observed,bias,prior,support,strength,learned=kind=='learned_horizontal')[0]
        if kind in SPECIALIST_LEVELS or kind in ('learned_horizontal_mixed','learned_horizontal_certified',
                                                  'learned_level_mixed','learned_horizontal_adaptive',
                                                  'learned_level_adaptive'):
            from .sensor_gradient import split_gain_statistics

            coherence,_,_,_ = split_gain_statistics(observed,base,support)
            trust = ((coherence-.008)/.010).clamp(0,1)
            if kind == 'learned_horizontal_certified':
                trust = coherence >= .012
            if not trust.any():
                return prior
            if kind in SPECIALIST_LEVELS:
                fixed = self.gradient_reconstruction(observed,bias,prior,support,.25*trust,learned=True,
                                                     use_level=True,reference=True)[0]
                blend = ((coherence-.028)/.020).clamp(0,1)
                if kind == 'learned_level_reference' or not blend.any():
                    return fixed
                native_fractions = {'learned_level_native_horizontal':1.,'learned_level_native_horizontal_half':.5}
                native = native_fractions.get(kind,0.)
                scene_fit = {'learned_level_scene_offset':'offset','learned_level_scene_affine':'affine'}.get(kind)
                specialist = self.gradient_reconstruction(observed,bias,prior,support,strength*trust,
                                                          learned=True,use_level=True,native_horizontal=native,
                                                          scene_fit=scene_fit,
                                                          use_context=kind != 'learned_level_context_off',
                                                          use_vertical=kind != 'learned_level_vertical_off',
                                                          local_vertical_limits=kind == 'learned_level_vertical_range',
                                                          use_screen=kind != 'learned_level_screen_off')[0]
                if native or kind in ('learned_level_context_off','learned_level_vertical_off',
                                      'learned_level_vertical_range','learned_level_screen_off'):
                    kind = 'learned_level_conserve'
                if scene_fit is not None:
                    kind = 'learned_level_halfconserve'
                return self.fuse_specialist(prior,support,fixed,specialist,blend,kind)
            if kind.endswith('_adaptive'):
                trust = trust*(1+((coherence-.03)/.02).clamp(0,1))
            return self.gradient_reconstruction(observed,bias,prior,support,strength*trust,learned=True,
                                                use_level=kind in ('learned_level_mixed','learned_level_adaptive'))[0]
        if kind in ('prior_direct','prior_native','prior_solver_control'):
            return self.reconstruct_with_scene_prior(observed,prior,support,strength,kind)
        if kind in ('blind_context_levels','blind_context_guarded','blind_context_no_geometry'):
            active = support & (observed > 1/255) & (observed < 254/255)
            offset = self.blind_context.estimate_columns(observed,base,active,
                                                         confidence=kind != 'blind_context_levels',
                                                         geometry=kind != 'blind_context_no_geometry')
            return project_affine_candidate(base + offset, prior, active, strength, cap, 'joint_level')
        if kind == 'selected_levels':
            features, shifts, _ = self.selector_inputs(observed, prior, support)
            candidate = base + self.selector(features, shifts).unsqueeze(-2)
            return project_affine_candidate(candidate, prior, support, strength, cap, 'joint_level')
        if kind in ('registered_levels', 'unshifted_levels'):
            from .registered_columns import registered_column_offset

            row_shifts = (-3, -1, 0, 1, 3) if kind == 'registered_levels' else (0,)
            offset = registered_column_offset(observed, base, row_shifts)
            return project_affine_candidate(base + offset, prior, support, strength, cap, 'joint_level')
        if kind in ('censored_affine', 'censored_unit'):
            from .sensor_gradient import censored_readout_candidate

            candidate, inconsistent = censored_readout_candidate(observed, base, fit_gain=kind == 'censored_affine')
            return project_affine_candidate(candidate, prior, support & inconsistent, strength, cap, 'joint_full')
        if kind in ('prior_gain_detail','registered_gain_detail','same_row_gain_detail'):
            from .sensor_gradient import recover_native_affine_detail

            gain, _ = self.gain_proposal(observed, base, kind)
            return recover_native_affine_detail(observed, prior, support, strength, cap, column_gain=gain)
        reflect = {
            'reflections': (tuple(REFLECTIONS), 'joint_full'),
            'reflect_horizontal': (('horizontal',), 'joint_full'),
            'reflect_vertical': (('vertical',), 'joint_full'),
            'reflect_horizontal_level': (('horizontal',), 'joint_level'),
            'reflect_vertical_level': (('vertical',), 'joint_level'),
            'reflection_levels': (tuple(REFLECTIONS), 'joint_level'),
            'reflection_details': (tuple(REFLECTIONS), 'joint_centered'),
        }
        if kind in reflect:
            directions, projection = reflect[kind]
            views = [self.reflected_view(observed, REFLECTIONS[direction]) for direction in directions]
            candidate = (base + sum(views)) / (1 + len(views))
            return project_affine_candidate(candidate, prior, support, strength, cap, projection)
        if kind not in ('antithetic', 'stable_antithetic', 'stable_level'):
            raise ValueError(f'Unknown intervention mode: {kind}')
        column = torch.arange(observed.size(-1), device=observed.device, dtype=observed.dtype)
        stripe = self.cfg['intervention_dn']/255 * (
            .6*torch.sin(2*math.pi*column/17) + .4*torch.sin(2*math.pi*column/43))
        high, low = observed + stripe, observed - stripe
        active = support & (high > 1/255) & (high < 254/255) & (low > 1/255) & (low < 254/255)
        a = self.restore_view(high.clamp(0, 1))
        b = self.restore_view(low.clamp(0, 1))
        candidate = (a + b) * .5
        if kind != 'antithetic':
            sensitivity_dn = (a - b).abs()*127.5
            trust = 1/(1+(sensitivity_dn/3)**2)
            candidate = torch.lerp(base, candidate, trust)
        projection = 'joint_level' if kind == 'stable_level' else 'joint_full'
        return project_affine_candidate(candidate, prior, active, strength, cap, projection)
