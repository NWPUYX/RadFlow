"""Counterfactual readout attribution on simulated development frames."""

from itertools import product

import torch

from .gradient_reconciliation import reconcile_native_gradients
from .joint_affine import project_affine_candidate
from .sensor_gradient import split_gain_statistics
from .spatial_limits import allowed_range


def screen_capacity(model, raw, bias, prior, support, true_gain, true_offset, ideal):
    """Use a feasible development target to isolate residual limits and the screen."""
    base,cap = prior.clamp(0,1),model.cfg['cap_dn']/255.
    decoded = (raw+.5/255-true_offset)/true_gain
    visible = support & (raw > 1/255) & (raw < 254/255)
    estimate = model.specialist_readout(raw,base,support)[0]
    _,level = model.gradient_student(raw,base,estimate,bias,support,cap,with_level=True)
    data = project_affine_candidate(decoded,prior,visible,.25,cap,'joint_full').clamp(0,1)
    level_data = project_affine_candidate(base+level,prior,visible,1.,cap,'joint_level').clamp(0,1)
    data = project_affine_candidate(data+level_data-base,prior,support,1.,cap,'joint_full').clamp(0,1)
    ideal_update = ideal-base
    target_x = ideal_update.diff(dim=-1)
    adjustment = (ideal.diff(dim=-2)-raw.diff(dim=-2)/true_gain).clamp(-cap,cap)

    def run(anchor, change, local):
        update = reconcile_native_gradients(raw,base,support,true_gain,anchor,cap,horizontal=.85,interface=True,
                                             horizontal_target=target_x,vertical_adjustment=change,
                                             local_vertical_limits=local)
        return project_affine_candidate(base+update,prior,support,1.,cap,'joint_full')

    return {'oracle_horizontal_global_limit':run(data,None,False),
            'oracle_horizontal_local_limit':run(data,None,True),
            'oracle_two_directions_global_limit':run(data,adjustment,False),
            'oracle_two_directions_local_limit':run(data,adjustment,True),
            'oracle_two_directions_screen':run(ideal,ideal.diff(dim=-2)-raw.diff(dim=-2)/true_gain,True),
            'oracle_feasible_target':torch.where(support,ideal,prior)}


def constraint_interventions(model, raw, bias, prior, support, clean, true_gain, intercept, option):
    """Independently substitute known centered readout and feasible scene gradients."""
    base,cap = prior.clamp(0,1),model.cfg['cap_dn']/255.
    estimated,gain,active = model.specialist_readout(raw,base,support)
    pivot = (base*active).sum(dim=-2,keepdim=True)/active.sum(dim=-2,keepdim=True).clamp_min(1)
    linear_readout = raw+.5/255
    anchor = (linear_readout-gain*(estimated-pivot))[...,:1,:]
    known_anchor = true_gain*pivot+intercept
    target,level = model.gradient_student(raw,base,estimated,bias,support,cap,with_level=True)
    low,high = allowed_range(base,support,cap)
    feasible = clean.clamp(min=low,max=high)
    known_target = (feasible-base).diff(dim=-1)
    coherence,_,_,_ = split_gain_statistics(raw,base,support)
    trust = ((coherence-.008)/.010).clamp(0,1)
    blend = ((coherence-.028)/.020).clamp(0,1)
    fixed = model(raw,bias,prior,support,.25,'learned_level_reference')

    def replay(slope, center, horizontal, strength, kind, *, full_route=False):
        decoded = (linear_readout-center)/slope+pivot
        applied_strength = strength if full_route else strength*trust
        applied_blend = torch.ones_like(blend) if full_route else blend
        specialist,_ = model.gradient_reconstruction(
            raw,bias,prior,support,applied_strength,learned=True,use_level=True,
            readout=(decoded,slope,active),fields=(horizontal,level))
        return model.fuse_specialist(prior,support,fixed,specialist,applied_blend,kind)

    strength,kind = option['strength'],option['kind']
    variants = {}
    for use_gain,use_center,use_target in product((False,True),repeat=3):
        name = ''.join(str(int(flag)) for flag in (use_gain,use_center,use_target))
        variants['readout_'+name] = replay(true_gain if use_gain else gain,
                                           known_anchor if use_center else anchor,
                                           known_target if use_target else target,
                                           strength,kind)
    variants['readout_111_free_level'] = replay(true_gain,known_anchor,known_target,strength,
                                                'learned_level_specialist')
    variants['readout_111_full_step'] = replay(true_gain,known_anchor,known_target,1.,'learned_level_specialist')
    variants['readout_000_full_route'] = replay(gain,anchor,target,strength,kind,full_route=True)
    variants['readout_111_full_route'] = replay(true_gain,known_anchor,known_target,1.,'learned_level_specialist',
                                               full_route=True)
    variants['known_readout_direct'] = project_affine_candidate(
        (linear_readout-intercept)/true_gain,prior,active,1.,cap,'joint_full')
    variants['feasible_mse'] = torch.where(support,feasible,prior)
    return variants, (float(coherence.mean()),float(trust.mean()),float(blend.mean()))
