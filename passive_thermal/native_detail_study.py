"""Development, matched controls and frozen official evaluation for native detail."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .column_correction import digest, load_development, perturb, quantize, window
from .column_cycle import launch_job
from .column_mean_study import radiometric_components, summarize_mean
from .gain_eval import reference_masks
from .gain_study import frozen_bias, statistics
from .native_detail import NativeDetail, vertical_average, zero_level_box
from .public_destripe import author_ascnet, generate_author_default, load_input_manifest, read_image
from .run import save_checkpoint
from .scene_reference import long_columns
from .study import load, save


REGIONS = ('vertical_edge', 'low_texture')


def methods(cfg):
    if cfg.get('view_consensus'):
        return 'rf20_consensus','rf19_off'
    if cfg.get('joint_affine'):
        return 'rf19_affine','rf18_off'
    if cfg.get('anchored_detail'):
        return 'rf18_ac','rf17_off'
    if cfg.get('context_residual'):
        return 'rf17_context','rf14_off'
    if cfg.get('joint_refine'):
        return 'rf17_on','rf14_off'
    if cfg.get('physical_restore'):
        return 'rf16_on','rf14_off'
    return ('rf15_on', 'rf14_off') if cfg.get('level_refine') else ('rf14_on', 'rf13_off')


def frozen(root, cfg):
    project = root.parents[1]
    pins = load(root / 'reference_pins.json')
    states = {}
    bias, development, inputs = frozen_bias(root, cfg['device'])
    if cfg.get('view_consensus'):
        from .interventional_consensus import InterventionalConsensus
        pin = pins['rf19']
        checkpoint = project / pin['checkpoint']
        previous = checkpoint.parents[3]
        if digest(checkpoint) != pin['weights_sha256'] or load(previous/'phase_inputs.json') != inputs:
            raise ValueError('Frozen RF19 weights or protocol changed')
        selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
        baseline = frozen(previous, {**selected['config'], 'device':cfg['device']})[0]
        baseline.load_state_dict(selected['state'], strict=True)
        return InterventionalConsensus(cfg, baseline, bias, selected['option']), bias, development, inputs
    if cfg.get('joint_affine'):
        from .joint_affine import JointNativeAffine
        pin = pins['rf18']
        checkpoint = project / pin['checkpoint']
        previous = checkpoint.parents[3]
        if digest(checkpoint) != pin['weights_sha256'] or load(previous/'phase_inputs.json') != inputs:
            raise ValueError('Frozen RF18 weights or protocol changed')
        selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
        baseline = frozen(previous, {**selected['config'], 'device':cfg['device']})[0]
        baseline.load_state_dict(selected['state'], strict=True)
        return JointNativeAffine(cfg, baseline, selected['option']), bias, development, inputs
    for name, pin in pins.items():
        checkpoint = project / pin['checkpoint']
        if digest(checkpoint) != pin['weights_sha256'] or load(checkpoint.parents[3] / 'phase_inputs.json') != inputs:
            raise ValueError(f'Frozen {name} weights or protocol changed')
        states[name] = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if any(cfg.get(key) for key in ('level_refine', 'physical_restore', 'joint_refine', 'context_residual')):
        selected = states['rf14']
        parent = NativeDetail({**selected['config'], 'device':cfg['device']}, states['rf13'], states['rf11'])
        parent.load_state_dict(selected['state'], strict=True)
        if cfg.get('context_residual'):
            from .context_residual import ContextResidual
            scene = None
            option = selected['option']
            if cfg.get('anchored_detail'):
                rf17 = states['rf17']
                rf17_cfg = {**rf17['config'], 'device':cfg['device']}
                rf17_scene = author_ascnet(Path(inputs['ascnet']), cfg['device'], pretrained=False)
                parent = ContextResidual(rf17_cfg, parent, option, scene_network=rf17_scene)
                parent.load_state_dict(rf17['state'], strict=True)
                option = rf17['option']
                if cfg.get('author_scene_backbone'):
                    scene = deepcopy(parent.scene_network).requires_grad_(True)
            elif cfg.get('author_scene_backbone'):
                scene = author_ascnet(Path(inputs['ascnet']), cfg['device'], pretrained=False)
            model = ContextResidual(cfg, parent, option, scene_network=scene)
            if cfg.get('gain_aux_detail_round'):
                folder = root / 'rounds' / cfg['gain_aux_detail_round']
                weights = folder / 'weights/mean.pt'
                if digest(weights) != load(folder/'decision_metrics.json')['sha256']:
                    raise ValueError('Frozen saturation detail checkpoint changed')
                auxiliary = torch.load(weights, map_location='cpu', weights_only=True)
                aux_cfg = {**auxiliary['config'], 'device':cfg['device']}
                detail = ContextResidual(aux_cfg, torch.nn.Identity(), {})
                detail.load_state_dict({name: value for name, value in auxiliary['state'].items()
                                        if not name.startswith('baseline.')}, strict=True)
                model.gain_aux_detail = detail.eval().requires_grad_(False)
                model.gain_aux_option = auxiliary['option']
        elif cfg.get('joint_refine'):
            from .joint_refinement import JointRefinement
            model = JointRefinement(cfg,parent,selected['option'])
        elif cfg.get('physical_restore'):
            from .physical_scene import InversionRefinement
            model = InversionRefinement(cfg, parent, selected['option'])
        else:
            from .native_levels import ColumnLevels
            model = ColumnLevels(cfg, parent, selected['option'])
    else:
        model = NativeDetail(cfg, states['rf13'], states['rf11'])
    return model, bias, development, inputs


@torch.no_grad()
def example(model, bias_model, clean, observed):
    bias = bias_model(observed)[0]
    return clean, observed, bias, *model.prepared(observed, bias)


def wide_stripes(clean, case, rng, maximum):
    size = (clean.size(0),4,clean.size(-1))
    sigma = rng.uniform(0,maximum,(size[0],size[1],1))
    coefficients = torch.as_tensor(rng.normal(size=size)*sigma,device=clean.device,dtype=clean.dtype)
    bias, gain, second, third = (value[:,None,None] for value in coefficients.unbind(1))
    if case == 'case0':
        return quantize(clean + bias)
    return quantize(clean * (1 + gain + second.square() + third.pow(3)) + bias)


def stress_affine_perturb(clean, case, rng, sigmas=None, *, high_gain=False):
    shape = (clean.size(0), 2, 1)
    if sigmas is None:
        strong = rng.random(shape) < .65
        if high_gain:
            strong[:,1,:] = True
        sigmas = rng.uniform(np.where(strong, .06, .02), np.where(strong, .08, .045))
    else:
        sigmas = np.asarray(sigmas).reshape(1, 2, 1)
    draws = rng.standard_normal((len(clean), 2, clean.size(-1))) * sigmas
    offset, delta = (value[:, None, None, :] for value in torch.as_tensor(draws, device=clean.device,
                                                                           dtype=clean.dtype).unbind(dim=1))
    gain = 1 + delta if case == 'case1' else torch.ones_like(delta)
    return quantize(clean * gain + offset), gain, offset


@torch.no_grad()
def bank(model, bias_model, development, split, seed, cases, *, stress=None):
    clean = load_development(development, split, model.cfg['device'])
    calibration = split == 'train' and model.cfg.get('stress_affine_calibration')
    paired_student = split == 'train' and model.cfg.get('paired_student')
    calibrated_specialist = split == 'train' and model.cfg.get('calibrated_specialist')
    author_gaussian = split == 'train' and model.cfg.get('author_gaussian_training')
    stress_training = split == 'train' and (calibration or model.cfg.get('blind_context_calibration')
                                            or model.cfg.get('projected_student') or model.cfg.get('gradient_student'))
    if split == 'train' and model.cfg.get('exposure_augmentation'):
        rng = np.random.default_rng(10007 + seed)
        shape = (len(clean),1,1,1)
        gain = torch.as_tensor(rng.uniform(.78, 1.25, shape),device=clean.device,dtype=clean.dtype)
        offset = torch.as_tensor(rng.uniform(-.07, .07, shape),device=clean.device,dtype=clean.dtype)
        clean = ((clean*gain+offset).clamp(0,1)*255).round()/255
    if split == 'train' and model.cfg.get('author_training_manifest'):
        from .author_training import samples
        manifest = Path(model.cfg['author_training_manifest'])
        if digest(manifest) != model.cfg['author_training_manifest_sha256']:
            raise ValueError('Audited author training subset changed')
        extra = samples(manifest,model.cfg['author_supplement_count'],seed,clean.device)
        clean = torch.cat((clean,extra),0)
    if stress_training and not author_gaussian:
        rng = np.random.default_rng(1181 + seed)
        choices = torch.as_tensor(rng.integers(0, 4, len(clean)),device=clean.device)
        scale = torch.where(choices == 0, 1., .65).to(clean.dtype)
        translation = (choices-1).clamp_min(0).to(clean.dtype)*.175
        clean = ((clean*scale[:,None,None,None] + translation[:,None,None,None])*255).round()/255
    output = {}
    for index, case in enumerate(cases):
        rng = np.random.default_rng(seed+index)
        wide = model.cfg.get('wide_training_noise', {}).get(str(seed)) if split == 'train' else None
        gain_target = None
        if case == 'clean':
            corrupted = clean
        elif author_gaussian and case == 'case1':
            published_rng = np.random.RandomState(seed+index)
            drawn = [generate_author_default(frame,published_rng,return_coefficients=True)
                     for frame in clean.cpu().split(1)]
            corrupted,true_gain,true_offset = (torch.cat([record[i] for record in drawn]).to(clean.device)
                                                for i in (0,2,3))
        elif stress_training or stress is not None:
            corrupted, true_gain, true_offset = stress_affine_perturb(
                clean,case,rng,stress,high_gain=split=='train' and model.cfg.get('high_gain_specialist',False))
        elif wide:
            corrupted = wide_stripes(clean, case, rng, wide)
        else:
            corrupted, _, gain_target = perturb(clean, case, rng)
        output[case] = [tuple(value.cpu() for value in example(model, bias_model, x, y))
                        for x, y in zip(clean.split(1), corrupted.split(1), strict=True)]
        if (calibration or paired_student or calibrated_specialist) and case != 'clean':
            output[case] = [(*item, gain.cpu(), offset.cpu()) for item, gain, offset in
                            zip(output[case], true_gain.split(1), true_offset.split(1), strict=True)]
        if split == 'train' and model.cfg.get('native_gain_calibration'):
            if gain_target is None:
                raise ValueError('Acquisition calibration needs a recorded synthetic gain for each training frame')
            output[case] = [(*sample, gain.cpu()) for sample, gain in
                            zip(output[case], (1 + gain_target[:, None, None, :]).split(1), strict=True)]
        print(f'RF14 cached {split} {seed} {case} ({len(output[case])} frames)', flush=True)
    return output


def ssim_factors(restored, clean, kernel):
    horizontal = kernel.sum(-2, keepdim=True)
    vertical = kernel.sum(-1, keepdim=True)

    def blurred(image):
        return F.conv2d(F.conv2d(image, horizontal, padding=(0,5)), vertical, padding=(5,0))

    a, b = blurred(restored), blurred(clean)
    a_var = blurred(restored.square()) - a.square()
    b_var = blurred(clean.square()) - b.square()
    covariance = blurred(restored * clean) - a*b
    luminance = (2*a*b + .01**2) / (a.square() + b.square() + .01**2)
    structure = (2*covariance + .03**2) / (a_var + b_var + .03**2).clamp_min(1e-6)
    return luminance, structure


def sample_scores(model, sample, option, kernel, *, clean_case=False, ceiling=False):
    truth, observed, bias, prior, enabled, support = sample
    output = model(observed, bias, prior, support, option['strength'], option['kind'])
    if not torch.equal(output[~support], prior[~support]):
        raise RuntimeError('RF14 changed protected pixels')
    if clean_case and not (torch.equal(output, bias) and torch.equal(prior, bias)):
        raise RuntimeError('RF14 failed the exact clean fallback')
    level_delta = (output.clamp(0,1).double() - prior.clamp(0,1).double()).mean(-2).abs().amax().item()
    if (methods(model.cfg)[0] == 'rf14_on' or model.cfg.get('anchored_detail')) and level_delta >= 2e-7:
        raise RuntimeError('Detail correction changed frozen column means after clipping')
    masks = reference_masks(truth)
    outputs = dict(zip(methods(model.cfg), (output, prior), strict=True))
    if ceiling:
        base = prior.clamp(0,1)
        cap = model.cfg['cap_dn']/255
        target = truth-base
        parts = zero_level_box(target, base, support, cap)
        outputs['ac_ceiling'] = torch.where(support, base + parts, prior)
        if model.cfg.get('physical_restore'):
            outputs['protected_ceiling'] = torch.where(support, truth, prior)
    scores = {}
    for key, prediction in outputs.items():
        stats = statistics(truth, prediction, bias, masks, enabled, kernel)
        stats.update(radiometric_components(prediction, truth, spectrum=True))
        if kernel is not None:
            light, structure = ssim_factors(prediction.clamp(0,1), truth, kernel)
            stats['luminance'] = float(light.mean())
            stats['structure'] = float(structure.mean())
        if ceiling:
            err = prediction.clamp(0,1).double() - truth.double()
            ac_error = (err - err.mean(-2,keepdim=True)).square()
            clipped = (observed <= 1/255) | (observed >= 254/255)
            groups = {'saturated_free':clipped & support, 'interior_free':~clipped & support,
                      'protected':~support, 'native_vertical_edges':masks['vertical_edge']}
            stats['ac_strata'] = {name:[int(region.sum()),float(ac_error.masked_fill(~region,0).sum())]
                                 for name,region in groups.items()}
        scores[key] = stats
    return scores, level_delta


def summarize(rows):
    result = summarize_mean(rows)
    for method in result:
        for key in ('luminance', 'structure'):
            if key in rows[0][method]:
                result[method][key] = float(np.mean([row[method][key] for row in rows]))
        if 'ac_strata' in rows[0][method]:
            sums = {}
            for group in rows[0][method]['ac_strata']:
                count = sum(row[method]['ac_strata'][group][0] for row in rows)
                energy = sum(row[method]['ac_strata'][group][1] for row in rows)
                sums[group] = {'pixels':count,'energy':energy,'mse':energy/count if count else None}
            result[method]['ac_strata'] = sums
    return result


def differences(means, names):
    on, off = (means[key] for key in names)
    return {**{key:on['author_scores'][key]-off['author_scores'][key] for key in ('psnr','ssim')},
            **{key:on[key]-off[key] for key in ('structure','luminance')},
            **{key:on[key]/max(off[key],1e-15)-1 for key in ('long_wave_dc_mse','clipped_ac_mse')},
            **{key:on[key]['worsened_fraction'] for key in REGIONS}}


@torch.no_grad()
def validate(model, panel, option, *, ceiling=False):
    model.eval()
    device = model.cfg['device']
    kernel = window(device)
    scores, means = {}, {}
    leak = 0.
    for seed, packet in panel.items():
        means[str(seed)] = {}
        for case, group in packet.items():
            rows = []
            for sample in group:
                metrics, level = sample_scores(model, tuple(value.to(device) for value in sample), option,
                                              None if case == 'clean' else kernel, clean_case=case=='clean',
                                              ceiling=ceiling and case=='case1')
                rows.append(metrics)
                leak = max(leak, level)
            means[str(seed)][case] = summarize(rows)
        scores[str(seed)] = {case:differences(means[str(seed)][case], methods(model.cfg)) for case in ('case0','case1')}
    mixed = [v['case1'] for v in scores.values()]
    all_cases = [row for v in scores.values() for row in v.values()]
    safe = all(max(row[key] for key in REGIONS) < .08 for row in all_cases)
    stable = min(row['psnr'] for row in all_cases) >= -.025 and min(row['ssim'] for row in all_cases) >= -.00010
    gain = min(row['psnr'] for row in mixed)
    structure = min(row['ssim'] for row in mixed)
    ac = -max(row['clipped_ac_mse'] for row in mixed)
    mechanism = ac > 0
    if model.cfg.get('level_refine'):
        mechanism = (max(row['long_wave_dc_mse'] for row in mixed) < 0 and ac > -.015)
    if any(model.cfg.get(key) for key in ('physical_restore', 'joint_refine', 'context_residual')):
        mechanism = (max(row['long_wave_dc_mse'] for row in mixed) < .005 and ac > -.008)
    if model.cfg.get('anchored_detail'):
        mechanism = ac > 0 and leak < 2e-7
    if model.cfg.get('joint_affine') or model.cfg.get('view_consensus'):
        dc = max(row['long_wave_dc_mse'] for row in mixed)
        mechanism = (dc < 0 and ac > -.015) or (dc < .005 and ac > 0)
    promoted = safe and stable and mechanism and gain > 0 and structure >= 0
    return {'rank':[safe,promoted,stable,mechanism,structure>=0,gain,structure,ac], 'promoted':promoted,
            'panel':scores, 'means':means, 'max_dc_shift':leak, 'clean_exact':True}


@torch.no_grad()
def development_ascnet(panel, inputs, device):
    from .public_destripe import scores
    external = author_ascnet(Path(inputs['ascnet']), device)
    kernel = window(device)
    result = {}
    for seed, cases in panel.items():
        entries = []
        for clean, observed, *_ in cases['case1']:
            clean, observed = clean.to(device), observed.to(device)
            prediction = external(observed).clamp(0, 1)
            row = {**scores(prediction, clean, kernel), **radiometric_components(prediction, clean, spectrum=True)}
            entries.append(row)
        result[str(seed)] = {key: float(np.mean([row[key] for row in entries])) for key in entries[0]}
    return result


@torch.no_grad()
def author_native_development(root, development, inputs, device, rounds, seeds, *, current=None, options=()):
    """Compare locked weights under the public synthesis on development scenes."""
    models = []
    for label in rounds:
        folder = root/'rounds'/label
        checkpoint = folder/'weights/mean.pt'
        record = load(folder/'decision_metrics.json')
        if digest(checkpoint) != record['sha256']:
            raise ValueError(f'Changed development control checkpoint {label}')
        payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
        model,bias,_,_ = frozen(root,{**payload['config'],'device':device})
        model.load_state_dict(payload['state'],strict=True)
        models.append((model.eval(),bias,[(label,record['option'])]))
    current_options = [(f"current/{option['kind']}/{option['strength']:g}",option) for option in options]
    if current_options:
        model,bias = current
        models.append((model.eval(),bias,current_options))
    external = author_ascnet(Path(inputs['ascnet']),device)
    kernel = window(device)
    scenes = load_development(development,'validation','cpu').split(1)
    for model,bias,arms in models:
        for source in scenes:
            clean = source.to(device)
            _,_,aux,prior,_,support = example(model,bias,clean,clean)
            for label,option in arms:
                restored = model(clean,aux,prior,support,option['strength'],option['kind'])
                if not torch.equal(restored,aux) or not torch.equal(prior,aux):
                    raise RuntimeError(f'Clean development fallback changed for {label}')
    result = {}
    for seed in seeds:
        rng = np.random.RandomState(seed)
        rows = []
        for source in scenes:
            data,degradation = generate_author_default(source,rng)
            clean,raw = source.to(device),data.to(device)
            masks = reference_masks(clean)
            entries = {}
            shared_bias = None
            for model,bias,arms in models:
                _,_,aux,prior,enabled,support = example(model,bias,clean,raw)
                if shared_bias is not None and not torch.equal(aux,shared_bias):
                    raise RuntimeError(f'Development candidate {arms[0][0]} uses a different miscorrection reference')
                shared_bias = aux
                for label,option in arms:
                    prediction = model(raw,aux,prior,support,option['strength'],option['kind'])
                    if not torch.equal(prediction[~support],prior[~support]):
                        raise RuntimeError(f'Development candidate {label} changed protected pixels')
                    if ((prediction.clamp(0,1)-prior.clamp(0,1)).abs()[support]>model.cfg['cap_dn']/255+1e-7).any():
                        raise RuntimeError(f'Development candidate {label} exceeded the pixel correction limit')
                    entries[label] = {**statistics(clean,prediction,aux,masks,enabled,kernel),
                                      **radiometric_components(prediction,clean,spectrum=True)}
            external_prediction = external(raw).clamp(0,1)
            entries['ascnet'] = {**statistics(clean,external_prediction,shared_bias,masks,enabled,kernel),
                                 **radiometric_components(external_prediction,clean,spectrum=True)}
            rows.append((degradation,entries))
        result[str(seed)] = {'means':summarize([methods for _,methods in rows]),'scenes':[
            {'degradation':description,'scores':{key:{'author_scores':values['author_scores'],
                                                       **{region:values[region] for region in REGIONS}}
                                                  for key,values in methods.items()}}
            for description,methods in rows]}
        print(f'Author-native Gaussian development seed {seed}: {len(rows)} scenes',flush=True)
    report = {'rounds':rounds,'clean_exact':True,'scene_count':len(scenes),'seeds':result}
    if current_options:
        report['current_options'] = dict(current_options)
    return report


@torch.no_grad()
def guarded_reference_diagnostic(panel, inputs, device):
    """Measure what the frozen support permits with an external development proposal."""
    reference = author_ascnet(Path(inputs['ascnet']), device)
    kernel = window(device)
    shares = (.25, .5, 1.)
    report = {}
    for seed, groups in panel.items():
        rows = []
        for sample in groups['case1']:
            clean, observed, bias, prior, enabled, support = (tensor.to(device) for tensor in sample)
            external = reference(observed).clamp(0, 1)
            base = prior.clamp(0, 1)
            proposals = {'frozen_base': prior, 'external': external}
            proposals.update({f'guarded_{share:g}': torch.where(support, torch.lerp(base, external, share), prior)
                              for share in shares})
            masks = reference_masks(clean)
            rows.append({key: {**statistics(clean, value, bias, masks, enabled, kernel),
                               **radiometric_components(value, clean, spectrum=True)}
                         for key, value in proposals.items()})
        report[str(seed)] = summarize(rows)
    return report


@torch.no_grad()
def support_headroom_diagnostic(panel, inputs, device):
    """Development counterfactuals for free, protected, and clipped pixels."""
    reference = author_ascnet(Path(inputs['ascnet']), device)
    kernel = window(device)
    report = {}
    for seed, groups in panel.items():
        report[str(seed)] = {}
        for case in ('case0', 'case1'):
            rows = []
            regions = {key: {'pixels':0, 'rf19_squared_error':0., 'ascnet_squared_error':0.}
                       for key in ('allowed_clipped', 'allowed_measured', 'protected')}
            for sample in groups[case]:
                clean, observed, bias, prior, enabled, support = (value.to(device) for value in sample)
                external = reference(observed).clamp(0, 1)
                clipped = (observed <= 0) | (observed >= 1)
                strata = {'allowed_clipped':support & clipped, 'allowed_measured':support & ~clipped,
                          'protected':~support}
                proposals = {'rf19':prior, 'ascnet':external, 'ascnet_allowed':torch.where(support, external, prior),
                             'ascnet_protected':torch.where(support, prior, external),
                             'truth_allowed':torch.where(support, clean, prior)}
                proposals.update({f'truth_{key}':torch.where(mask, clean, prior) for key, mask in strata.items()})
                masks = reference_masks(clean)
                rows.append({key: {**statistics(clean, value, bias, masks, enabled, kernel),
                                   **radiometric_components(value, clean, spectrum=True)}
                             for key, value in proposals.items()})
                baseline_error = (prior.clamp(0, 1) - clean).double().square()
                reference_error = (external - clean).double().square()
                for key, mask in strata.items():
                    regions[key]['pixels'] += int(mask.sum())
                    regions[key]['rf19_squared_error'] += float(baseline_error.masked_fill(~mask, 0).sum())
                    regions[key]['ascnet_squared_error'] += float(reference_error.masked_fill(~mask, 0).sum())
            report[str(seed)][case] = {'means':summarize(rows),'regions':regions}
    return report


@torch.no_grad()
def acquisition_stress_diagnostic(model, bias_model, development, inputs, option=None):
    """Measure fixed models across independently varied scene level, offset and gain."""
    device = model.cfg['device']
    reference = author_ascnet(Path(inputs['ascnet']), device)
    affine_oracle = model.cfg.get('acquisition_oracle_diagnostic', False)
    compare_registered_gain = model.cfg.get('registered_gain_diagnostic', False)
    measure_support_limits = model.cfg.get('support_limit_diagnostic', False)
    measure_structural_target = model.cfg.get('structural_target_diagnostic', False)
    measure_pair_limits = model.cfg.get('pair_limit_diagnostic', False)
    compare_affine_graph = model.cfg.get('affine_graph_diagnostic',False)
    measure_readout_interventions = model.cfg.get('readout_intervention_diagnostic',False)
    if measure_readout_interventions:
        from .readout_attribution import constraint_interventions
    measure_screen_capacity = model.cfg.get('screen_capacity_diagnostic',False)
    if measure_screen_capacity:
        from .readout_attribution import screen_capacity
        from .spatial_limits import allowed_range, maximize_window_ssim
    measure_affine_modes = model.cfg.get('affine_mode_diagnostic',False)
    if measure_affine_modes:
        from .affine_mode_attribution import attribute_affine_segment
        from .spatial_limits import allowed_range, maximize_window_ssim

        if option is None:
            raise ValueError('Affine-mode attribution requires a locked development candidate')
    measure_column_budget = model.cfg.get('column_budget_diagnostic',False)
    if measure_column_budget:
        from .column_moment import apply_column_moment, sensor_column_profiles
    report_gain_contrast = model.cfg.get('report_gain_contrast',False)
    if report_gain_contrast:
        from .sensor_gradient import column_gain_evidence, gain_contrast_evidence
    fixed_column_shape = model.cfg.get('fixed_column_shape_diagnostic',False)
    if fixed_column_shape:
        from .column_moment import readable_column_bands
        from .spatial_limits import fixed_column_quality_oracle
    if affine_oracle or measure_structural_target or compare_affine_graph:
        from .joint_affine import project_affine_candidate
    if affine_oracle or compare_registered_gain:
        from .sensor_gradient import recover_native_affine_detail
    if measure_support_limits:
        from .spatial_limits import allowed_range, maximize_window_ssim, ssim_upper_bound
    if measure_structural_target:
        from .spatial_limits import allowed_range, maximize_window_ssim, structural_window_attribution
    if measure_pair_limits:
        from .spatial_limits import measured_pair_difference, paired_difference_limits
    cap = model.cfg['cap_dn']/255.
    kernel = window(device)
    if measure_support_limits:
        precise_kernel = kernel.double()/kernel.double().sum()
    source = load_development(development, 'validation', device)
    seed = model.cfg['acquisition_stress_seed']
    shape = (source.size(0), 2, source.size(-1))
    draws = torch.as_tensor(np.random.default_rng(seed).standard_normal(shape), device=device, dtype=source.dtype)
    offset_draw, gain_draw = (value[:, None, None, :] for value in draws.unbind(dim=1))
    report = {}
    for exposure, (scale, translation) in {'native':(1.,0.),'dark':(.65,0.),
                                             'middle':(.65,.175),'bright':(.65,.35)}.items():
        truth = ((source * scale + translation) * 255).round() / 255
        results = {}
        for offset_sigma in (.03, .075):
            for gain_sigma in (.03, .075):
                if measure_structural_target and (offset_sigma != .075 or gain_sigma != .075):
                    continue
                if (measure_affine_modes or measure_column_budget or fixed_column_shape) and (offset_sigma != .075 or gain_sigma != .075):
                    continue
                if measure_pair_limits and offset_sigma != gain_sigma:
                    continue
                if compare_affine_graph and gain_sigma != .075:
                    continue
                if measure_readout_interventions and offset_sigma != gain_sigma:
                    continue
                gain = 1 + gain_sigma*gain_draw
                offset = offset_sigma*offset_draw
                observed = quantize(truth * gain + offset)
                rows, cover, bounds, precise_scores = [], [], [], {}
                gain_errors, window_totals = {}, {}
                pair_limits = []
                coefficient_errors = {}
                center_errors = {}
                readout_gates = []
                affine_modes = []
                gain_signal = []
                cases = zip(truth.split(1), observed.split(1), gain.split(1), offset.split(1), strict=True)
                for clean, raw, slope, intercept in cases:
                    _, _, bias, prior, enabled, support = example(model, bias_model, clean, raw)
                    if report_gain_contrast:
                        evidence = column_gain_evidence(raw,prior,support)
                        evidence['detector_contrast_floor'] = float(gain_contrast_evidence(raw,prior,support))
                        gain_signal.append(evidence)
                    external = reference(raw).clamp(0, 1)
                    masks = reference_masks(clean)
                    proposals = {'rf19': prior, 'ascnet': external}
                    if option is not None:
                        candidate = model(raw, bias, prior, support, option['strength'], option['kind'])
                        if not torch.equal(candidate[~support], prior[~support]):
                            raise RuntimeError('Stress candidate changed protected pixels')
                        proposals['candidate'] = candidate
                    if model.cfg.get('acquisition_arm_comparison') and offset_sigma == gain_sigma == .075:
                        for arm in model.cfg['options']:
                            key = f"{arm['kind']}/{arm['strength']:g}"
                            value = model(raw,bias,prior,support,arm['strength'],arm['kind'])
                            if not torch.equal(value[~support],prior[~support]):
                                raise RuntimeError(f'Stress arm {key} changed protected pixels')
                            proposals[key] = value
                    if fixed_column_shape:
                        control = proposals['learned_column_moment_short_exact/0.5']
                        boundary = proposals['learned_column_moment_short_boundary/0.5']
                        _,eligible = readable_column_bands(raw,support)
                        active = support&eligible
                        ideal = fixed_column_quality_oracle(clean,control,prior.clamp(0,1),active,cap,kernel,ssim_factors)
                        for image in (boundary,ideal):
                            levels = (image.clamp(0,1).double()-control.clamp(0,1).double()).mean(-2)
                            if (levels.abs().amax()>2e-7 or not torch.equal(image[~active],control[~active])
                                    or ((image-prior.clamp(0,1)).abs()[active]>cap+1e-7).any()):
                                raise RuntimeError('Fixed-moment structure diagnostic changed its permissions')
                        proposals['oracle_fixed_column_shape'] = ideal
                    if measure_readout_interventions and gain_sigma == .075:
                        variants,gates = constraint_interventions(model,raw,bias,prior,support,clean,slope,intercept,option)
                        if not torch.allclose(variants['readout_000'],candidate,rtol=0,atol=1e-6):
                            raise RuntimeError('Readout intervention did not reproduce factual control')
                        if any(not torch.equal(value[~support],prior[~support]) or
                               not ((value-prior.clamp(0,1)).abs()[support] <= cap+1e-7).all()
                               for value in variants.values()):
                            raise RuntimeError('Readout intervention exceeded pixel permissions')
                        proposals.update(variants)
                        readout_gates.append(gates)
                    if measure_screen_capacity and offset_sigma == gain_sigma == .075:
                        base = prior.clamp(0,1)
                        lower,upper = allowed_range(base,support,cap)
                        ideal = maximize_window_ssim(clean,lower,upper,kernel,ssim_factors)
                        capacity = screen_capacity(model,raw,bias,prior,support,slope,intercept,ideal)
                        if any(not torch.equal(value[~support],prior[~support]) or
                               not ((value-base).abs()[support] <= cap+1e-7).all()
                               for value in capacity.values()):
                            raise RuntimeError('Screen capacity estimate exceeded pixel permissions')
                        proposals.update(capacity)
                    if measure_affine_modes and offset_sigma == gain_sigma == .075:
                        base = prior.clamp(0,1)
                        lower,upper = allowed_range(base,support,cap)
                        ideal = maximize_window_ssim(clean,lower,upper,kernel,ssim_factors)
                        remaining = torch.where(support,ideal,candidate)
                        affine_modes.append({
                            'applied':attribute_affine_segment(prior,candidate,clean,support,kernel),
                            'remaining':attribute_affine_segment(candidate,remaining,clean,support,kernel),
                        })
                    if measure_column_budget:
                        anchor = model(raw,bias,prior,support,.5,'learned_level_conserve')
                        decoded = model.specialist_readout(raw,prior.clamp(0,1),support)[0]
                        _,_,eligible = sensor_column_profiles(raw,decoded,anchor,support)
                        permitted = support&eligible
                        ideal = ((clean-anchor.clamp(0,1))*permitted).sum(dim=-2,keepdim=True)
                        target = ideal/permitted.sum(dim=-2,keepdim=True).clamp_min(1)
                        for band in ('full','long','short'):
                            value = apply_column_moment(anchor,prior,support,target,eligible,cap,1.,band)
                            if not torch.equal(value[~support],prior[~support]):
                                raise RuntimeError(f'Column-moment oracle {band} changed protected pixels')
                            proposals[f'oracle_column_{band}'] = value
                        if model.cfg.get('column_allocation_diagnostic'):
                            for mode in ('uniform','ssim'):
                                value = apply_column_moment(anchor,prior,support,target,eligible,cap,1.,'short_exact',
                                                            allocation=mode)
                                if not torch.equal(value[~support],prior[~support]):
                                    raise RuntimeError(f'Column allocation oracle {mode} changed protected pixels')
                                proposals[f'oracle_column_short_exact_{mode}'] = value
                        if model.cfg.get('column_box_diagnostic'):
                            value = apply_column_moment(anchor,prior,support,target,eligible,cap,1.,'short_bounded')
                            if not torch.equal(value[~support],prior[~support]):
                                raise RuntimeError('Box-constrained column oracle changed protected pixels')
                            proposals['oracle_column_short_bounded'] = value
                    if affine_oracle:
                        valid = support & (raw > 1/255) & (raw < 254/255)
                        decoded = (raw + .5/255 - intercept) / slope
                        proposals['unit_detail'] = recover_native_affine_detail(raw, prior, support, .5, cap)
                        proposals['known_gain_detail'] = recover_native_affine_detail(raw, prior, support, .5, cap,
                                                                                     column_gain=slope)
                        for component in ('joint_full', 'joint_level'):
                            proposals[f'known_affine_{component}'] = project_affine_candidate(
                                decoded, prior, valid, .5, cap, component)
                    if compare_registered_gain:
                        measured = (support & (raw > 1/255) & (raw < 254/255)).any(dim=-2,keepdim=True)
                        for key in ('prior_gain_detail','same_row_gain_detail','registered_gain_detail'):
                            estimated, evidence = model.gain_proposal(raw, prior, key)
                            proposals[key] = recover_native_affine_detail(raw, prior, support, .5, cap,
                                                                         column_gain=estimated)
                            error = ((estimated-slope).square()*measured).sum().item()
                            gain_errors.setdefault(key, []).append((error,int(measured.sum()),int((evidence & measured).sum())))
                    if model.cfg.get('calibrated_specialist'):
                        base = prior.clamp(0,1)
                        active = support & (raw > 1/255) & (raw < 254/255)
                        measured = active.any(dim=-2,keepdim=True)
                        count = int(measured.sum())
                        specialist_gain = (model.specialist_readout(raw,base,support)[1] if
                                           model.cfg.get('axial_calibration') else model.gain_specialist(raw,base))
                        alternatives = {'frozen_gain':model.baseline.baseline.native_gain(raw,base),
                                        'specialist_gain':specialist_gain}
                        for key,estimated in alternatives.items():
                            error = ((estimated-slope).square()*measured).sum().item()
                            gain_errors.setdefault(key,[]).append((error,count,0))
                    if model.cfg.get('calibrated_center'):
                        base = prior.clamp(0,1)
                        native,gain_a,_,active_a,_ = model.affine_graph_proposal(raw,prior,support,'graph_frozen_affine')
                        specialist,gain_b,active_b = model.specialist_readout(raw,base,support)
                        active = active_a & active_b
                        mass = active.sum(dim=-2,keepdim=True)
                        measured = mass >= .25*raw.size(-2)
                        pivot = (base*active).sum(dim=-2,keepdim=True)/mass.clamp_min(1)
                        true_center = slope*pivot+intercept
                        for key,value,estimated_gain in (('frozen',native,gain_a),('specialist',specialist,gain_b)):
                            estimated_offset = ((raw+.5/255)/estimated_gain-value)[...,:1,:]
                            correction = ((estimated_gain*(pivot+estimated_offset)-true_center)*255).square()
                            center_errors.setdefault(key,[]).append((int(measured.sum()),float((correction*measured).sum())))
                    if measure_support_limits:
                        base = prior.clamp(0,1)
                        lower, upper = allowed_range(base,support,cap)
                        full_lower, full_upper = allowed_range(base,support,1.)
                        proposals['capped_mse_optimum'] = clean.clamp(min=lower,max=upper)
                        proposals['uncapped_mse_optimum'] = clean.clamp(min=full_lower,max=full_upper)
                        if offset_sigma == gain_sigma == .075:
                            proposals['capped_ssim_feasible'] = maximize_window_ssim(clean,lower,upper,kernel,ssim_factors)
                        capped = float(ssim_upper_bound(clean,base,support,lower,upper,precise_kernel))
                        uncapped = float(ssim_upper_bound(clean,base,support,full_lower,full_upper,precise_kernel))
                        bounds.append((capped,uncapped))
                        precise_clean = clean.double()
                        for key,value in proposals.items():
                            light, detail = ssim_factors(value.clamp(0,1).double(),precise_clean,precise_kernel)
                            precise = float((light*detail).mean())
                            if key.startswith('capped_') and precise > capped+1e-8:
                                raise RuntimeError(f'{key} exceeds its double-precision SSIM bound')
                            if key.startswith('uncapped_') and precise > uncapped+1e-8:
                                raise RuntimeError(f'{key} exceeds its double-precision SSIM bound')
                            precise_scores.setdefault(key,[]).append(precise)
                    if measure_structural_target:
                        base = prior.clamp(0,1)
                        lower,upper = allowed_range(base,support,cap)
                        structural = maximize_window_ssim(clean,lower,upper,kernel,ssim_factors)
                        student = model(raw,bias,prior,support,.5,'student_full')
                        if not torch.equal(student[~support],prior[~support]):
                            raise RuntimeError('Stress student changed protected pixels')
                        ablation = {'student_fixed':student.clamp(0,1),'feasible_joint':structural}
                        for label,projection in (('level','joint_level'),('detail','joint_centered')):
                            ablation[f'feasible_{label}'] = project_affine_candidate(structural,base,support,1.,cap,projection)
                        if any(not torch.equal(value[~support],base[~support]) for value in ablation.values()):
                            raise RuntimeError('Structural attribution must keep protected pixels fixed')
                        contributions = structural_window_attribution(clean,base,support,ablation,kernel,ssim_factors)
                        for key,groups in contributions.items():
                            for name,(count,delta) in groups.items():
                                totals = window_totals.setdefault(key,{}).setdefault(name,[0,0.])
                                totals[0] += count
                                totals[1] += delta
                        proposals.update(ablation)
                    if measure_pair_limits:
                        counter = quantize(clean*(2-slope)-intercept)
                        _, _, other_bias, other_prior, _, other_support = example(model,bias_model,clean,counter)
                        common = support & other_support & (raw > 1/255) & (raw < 254/255)
                        common &= (counter > 1/255) & (counter < 254/255)
                        first = model(raw,bias,prior,support,.5,'student_full').clamp(0,1)
                        second = model(counter,other_bias,other_prior,other_support,.5,'student_full').clamp(0,1)
                        base_a,base_b = prior.clamp(0,1),other_prior.clamp(0,1)
                        limit = paired_difference_limits(base_a,base_b,common,cap)
                        before = measured_pair_difference(base_a,base_b,common)
                        after = measured_pair_difference(first,second,common)
                        pair_limits.append((*limit,*before,*after))
                    if compare_affine_graph:
                        for arm in ('graph_frozen_affine','graph_same_row_affine','graph_registered_offset','graph_registered_affine'):
                            decoded,estimated_gain,estimated_offset,active,linked = model.affine_graph_proposal(
                                raw,prior,support,arm)
                            proposals[arm] = project_affine_candidate(decoded,prior,active,.25,cap,'joint_full')
                            count = active.sum(dim=-2,keepdim=True)
                            measured = count > 0
                            pivot = (clean*active).sum(dim=-2,keepdim=True)/count.clamp_min(1)
                            estimated_center = estimated_gain*(estimated_offset+pivot)
                            actual_center = intercept+slope*pivot
                            readout = (((estimated_center-actual_center)*255).square()*measured).sum().item()
                            gain_error = ((estimated_gain-slope).square()*measured).sum().item()
                            coefficient_errors.setdefault(arm,[]).append((int(measured.sum()),
                                                                          int((measured&linked).sum()),readout,gain_error))
                    rows.append({key:{**statistics(clean, value, bias, masks, enabled, kernel),
                                      **radiometric_components(value, clean, spectrum=True)}
                                 for key, value in proposals.items()})
                    clip = (raw <= 0) | (raw >= 1)
                    cover.append((float(clip.float().mean()), float((~support).float().mean())))
                clip_rate, protection_rate = np.mean(cover, axis=0).tolist()
                results[f'{offset_sigma:g}/{gain_sigma:g}'] = {
                    'offset_sigma':offset_sigma, 'gain_sigma':gain_sigma, 'clipped_fraction':clip_rate,
                    'protected_fraction':protection_rate, 'means':summarize(rows),
                }
                if model.cfg.get('acquisition_scene_scores') and offset_sigma == gain_sigma == .075:
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['scene_scores'] = [
                        {key:row[key]['author_scores'] for key in row} for row in rows]
                if gain_signal:
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['gain_signal'] = gain_signal
                if affine_modes:
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['affine_modes'] = affine_modes
                if gain_errors:
                    errors = results[f'{offset_sigma:g}/{gain_sigma:g}']['gain_errors'] = {}
                    for key, records in gain_errors.items():
                        error, population, connected = map(sum, zip(*records, strict=True))
                        errors[key] = {'rmse':float(np.sqrt(error/max(1,population))),
                                       'columns':population,'connected_columns':connected}
                if bounds:
                    capped, uncapped = np.mean(bounds,axis=0).tolist()
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['ssim_bound'] = {'capped':capped,'uncapped':uncapped}
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['precise_ssim'] = {
                        key:float(np.mean(values)) for key,values in precise_scores.items()}
                if window_totals:
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['structural_windows'] = {
                        key:{name:{'windows':count,'ssim_sum':delta,'average_ssim_delta':delta/max(1,count)}
                             for name,(count,delta) in groups.items()}
                        for key,groups in window_totals.items()}
                if pair_limits:
                    a,b,c,d,level,detail,frozen_level,frozen_detail,model_level,model_detail = map(sum,zip(*pair_limits))
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['pair_limits'] = {
                        'columns':a,'pixels':b,'disjoint_columns':c,'disjoint_pixels':d,
                        'oracle_level_dn2':level/max(1,a), 'rf19_level_dn2':frozen_level/max(1,a),
                        'student_level_dn2':model_level/max(1,a),'oracle_detail_dn2':detail/max(1,b),
                        'rf19_detail_dn2':frozen_detail/max(1,b),'student_detail_dn2':model_detail/max(1,b),
                    }
                if coefficient_errors:
                    errors = results[f'{offset_sigma:g}/{gain_sigma:g}']['affine_graph_errors'] = {}
                    for arm,values in coefficient_errors.items():
                        n,linked,b_error,a_error = map(sum,zip(*values))
                        errors[arm] = {'columns':n,'linked_columns':linked,
                                       'center_rmse_dn':float(np.sqrt(b_error/max(1,n))),
                                       'gain_rmse':float(np.sqrt(a_error/max(1,n)))}
                if center_errors:
                    errors = results[f'{offset_sigma:g}/{gain_sigma:g}']['center_errors'] = {}
                    for key,values in center_errors.items():
                        n,error = map(sum,zip(*values))
                        errors[key] = {'columns':n,'center_rmse_dn':float(np.sqrt(error/max(1,n)))}
                if readout_gates:
                    gates = np.asarray(readout_gates)
                    results[f'{offset_sigma:g}/{gain_sigma:g}']['readout_gates'] = {
                        'by_scene':gates.tolist(), 'columns':['coherence','trust','specialist_blend'],
                        'means':gates.mean(axis=0).tolist()}
        report[exposure] = results
    return {'seed':seed,'clean_frames':int(source.size(0)),'conditions':report}


@torch.no_grad()
def scene_proposal_diagnostic(model, panel):
    """Measure whether an independent proposal can cancel frozen RF14 errors."""
    from .public_destripe import scores

    device = model.cfg['device']
    kernel = window(device)
    report = {}
    for seed, groups in panel.items():
        report[str(seed)] = {}
        for case in ('case0', 'case1'):
            rows = []
            for sample in groups[case]:
                clean, observed, _, prior, _, support = (value.to(device) for value in sample)
                proposal = model.proposal(observed)
                base = prior.clamp(0, 1)
                correction = (proposal - base) * support
                cross_term = ((base - clean) * correction).mean()
                energy = correction.square().mean()
                optimal = (-cross_term / energy.clamp_min(1e-12)).clamp(0, 1)
                rows.append({
                    'baseline': scores(base, clean, kernel),
                    'standalone': scores(proposal, clean, kernel),
                    'quarter_blend': scores(base + .25 * correction, clean, kernel),
                    'oracle_blend': scores(base + optimal * correction, clean, kernel),
                    'oracle_share': float(optimal),
                    'residual_update_inner_product': float(cross_term),
                })
            report[str(seed)][case] = {
                'means': {key: {metric: float(np.mean([row[key][metric] for row in rows]))
                                for metric in ('psnr', 'ssim', 'mse')}
                          for key in ('baseline', 'standalone', 'quarter_blend', 'oracle_blend')},
                'oracle_positive_frames': sum(row['oracle_share'] > 0 for row in rows),
                'per_image': rows,
            }
    return report


@torch.no_grad()
def reflection_headroom_diagnostic(model, panel):
    """Use development truth only to bound the gain from selecting reflected views."""
    from .interventional_consensus import REFLECTIONS, minimum_mse_choices
    from .joint_affine import project_affine_candidate

    device = model.cfg['device']
    cap = model.cfg['cap_dn'] / 255.
    kernel = window(device)
    shares = (.25, .5, 1.)
    names = ['baseline'] + [f'{view}_{share:g}' for view in (*REFLECTIONS, 'mean') for share in shares]
    report = {}
    for seed, groups in panel.items():
        report[str(seed)] = {}
        for case in ('case0', 'case1'):
            rows, choices = [], {}
            for sample in groups[case]:
                clean, observed, bias, prior, enabled, support = (value.to(device) for value in sample)
                masks = reference_masks(clean)
                base = prior.clamp(0, 1)
                views = [model.reflected_view(observed, axes) for axes in REFLECTIONS.values()]
                views.append((base + sum(views)) / 4)
                proposals = {'baseline': prior}
                for component in ('joint_full', 'joint_level', 'joint_centered'):
                    candidates = [prior] + [project_affine_candidate(view, prior, support, share, cap, component)
                                            for view in views for share in shares]
                    oracles = minimum_mse_choices(torch.stack(candidates), clean)
                    proposals[f'{component}_mean_half'] = candidates[names.index('mean_0.5')]
                    for scale, (prediction, choice) in zip(('frame', 'column'), oracles, strict=True):
                        key = f'{component}_{scale}'
                        if not torch.equal(prediction[~support], prior[~support]):
                            raise RuntimeError('Reflection oracle changed protected pixels')
                        proposals[key] = prediction
                        chosen = choice.flatten() if scale == 'frame' else choice[0][support.any(-2, keepdim=True)]
                        choices.setdefault(key, torch.zeros(len(names), dtype=torch.long, device=device))
                        choices[key] += torch.bincount(chosen, minlength=len(names))
                rows.append({key: {**statistics(clean, value, bias, masks, enabled, kernel),
                                   **radiometric_components(value, clean, spectrum=True)}
                             for key, value in proposals.items()})
            report[str(seed)][case] = {
                'means': summarize(rows),
                'oracle_choices': {key: dict(zip(names, count.tolist(), strict=True)) for key, count in choices.items()},
            }
    return report


def train_reflection_selector(model, bias, development, cfg):
    """Fit observable mixing weights to the active training rows' mean error."""
    device = cfg['device']
    training = []
    for seed in cfg['training_seeds']:
        cases = bank(model, bias, development, 'train', seed, ('case0', 'case1'))
        for condition, samples in cases.items():
            for clean, observed, _, prior, _, support in samples:
                clean, observed, prior, support = (value.to(device) for value in (clean, observed, prior, support))
                features, shifts, mass = model.selector_inputs(observed, prior, support)
                target = ((clean - prior.clamp(0, 1)) * support).sum(dim=-2) / mass.clamp_min(1)
                training.append(tuple(value.cpu() for value in (features, shifts, mass, target)))
            print(f'Reflection selector cached training {seed} {condition} ({len(samples)} frames)', flush=True)
    optimizer = torch.optim.AdamW(model.selector.parameters(), lr=cfg['learning_rate'])
    rng = np.random.default_rng(cfg['seed'])
    batch_size = cfg['batch_size']
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        losses = []
        ordering = rng.permutation(len(training))
        for start in range(0, len(training), batch_size):
            rows = (training[index] for index in ordering[start:start+batch_size])
            features, shifts, mass, target = (torch.cat(values).to(device) for values in zip(*rows, strict=True))
            error = ((model.selector(features, shifts) - target) * 255).square()
            loss = (error * mass).sum() / mass.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.selector.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'Reflection selector training {epoch}/{cfg["epochs"]} column loss {np.mean(losses):.6f}', flush=True)
        yield epoch


def train_stress_calibration(model, bias, development, cfg):
    """Jointly learn sensor slope and readout at a measured scene pivot."""
    from .joint_affine import project_affine_candidate

    device = cfg['device']
    kernel = window(device)
    training = []
    for seed in cfg['training_seeds']:
        cases = bank(model, bias, development, 'train', seed, ('case0','case1'))
        training.extend(row for group in cases.values() for row in group)
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'])
    rng = np.random.default_rng(cfg['seed'])
    batch_size, cap = cfg['batch_size'], cfg['cap_dn']/255.
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses = []
        ordering = rng.permutation(len(training))
        for start in range(0, len(training), batch_size):
            rows = (training[index] for index in ordering[start:start+batch_size])
            clean, raw, _, prior, _, support, true_gain, true_offset = (
                torch.cat(values).to(device) for values in zip(*rows, strict=True))
            decoded, gain, offset, active = model.calibrated_readout(raw, prior, support)
            base = prior.clamp(0, 1)
            output = project_affine_candidate(decoded, prior, active, .5, cap, 'joint_full').clamp(0, 1)
            error = (output-clean)*255
            light, structure = ssim_factors(output, clean, kernel)
            counts = active.sum(dim=-2, keepdim=True)
            pivot = (base*active).sum(dim=-2, keepdim=True)/counts.clamp_min(1)
            visible = counts > 0
            gain_loss = (((gain-true_gain)*100).square()*visible).sum()/visible.sum().clamp_min(1)
            expected_readout = true_gain*pivot + true_offset
            center_error = (gain*(pivot+offset) - expected_readout)*255
            center_loss = (center_error.square()*visible).sum()/visible.sum().clamp_min(1)
            excess = (error.abs()-((base-clean)*255).abs()-1.5).clamp_min(0)
            weights = cfg['loss']
            loss = (error.square().mean() + weights['ssim']*(1-(light*structure).mean())
                    + weights['gain']*gain_loss + weights['center']*center_loss + weights['risk']*excess.square().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'Stress calibration training {epoch}/{cfg["epochs"]} loss {np.mean(losses):.6f}', flush=True)
        yield epoch


def train_blind_context(model, bias, development, cfg):
    """Fit the masked reference and its Laplace uncertainty on training scenes."""
    device = cfg['device']
    training = []
    projected_weight = cfg.get('blind_level_loss', 0.)
    fields = (0,1,3,5) if projected_weight else (0,1)
    for seed in cfg['training_seeds']:
        cases = bank(model, bias, development, 'train', seed, ('case0','case1'))
        training.extend(tuple(row[index] for index in fields) for group in cases.values() for row in group)
    parameters = list(model.blind_context.parameters())
    optimizer = torch.optim.AdamW(parameters,lr=cfg['learning_rate'])
    rng = np.random.default_rng(cfg['seed'])
    crop_height, crop_width = cfg['blind_context_patch']
    batch_size = cfg['batch_size']
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses = []
        ordering = rng.permutation(len(training))
        for start in range(0,len(training),batch_size):
            batch = []
            for index in ordering[start:start+batch_size]:
                sample = training[index]
                clean = sample[0]
                row = int(rng.integers(0,max(1,clean.size(-2)-crop_height+1)))
                column = int(rng.integers(0,max(1,clean.size(-1)-crop_width+1)))
                crop = (...,slice(row,row+crop_height),slice(column,column+crop_width))
                batch.append(tuple(value[crop] for value in sample))
            values = tuple(torch.cat(parts).to(device) for parts in zip(*batch,strict=True))
            clean, raw = values[:2]
            phase = int(rng.integers(4))
            reference, scale = model.blind_context(raw,phase)
            hidden = model.blind_context.withheld(raw,phase).expand_as(reference)
            error = (reference-vertical_average(clean,9))*255
            selected_scale = scale[hidden]
            selected_error = error[hidden]
            loss = (selected_error.abs()/selected_scale+selected_scale.log()).mean()
            loss = loss + .04*F.smooth_l1_loss(selected_error,torch.zeros_like(selected_error),beta=3.)
            if projected_weight:
                prior, support = values[2:]
                valid = hidden & support & (raw > 1/255) & (raw < 254/255)
                measured = valid.sum(dim=-2,keepdim=True)
                available = measured >= .25*raw.size(-2)
                estimate, _ = model.blind_context.weighted_shift(reference-vertical_average(prior,9),scale,valid)
                target = ((clean-prior)*valid).sum(dim=-2,keepdim=True)/measured.clamp_min(1)
                cap = cfg['cap_dn']/255.
                shift_error = (estimate-target.clamp(-cap,cap))*255
                level_loss = F.smooth_l1_loss(shift_error,torch.zeros_like(shift_error),beta=2.,reduction='none')
                loss += projected_weight*(level_loss*available).sum()/available.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'Blind spatial context training {epoch}/{cfg["epochs"]} loss {np.mean(losses):.6f}',flush=True)
        yield epoch


def train_projected_student(model, bias, development, cfg):
    """Learn feasible structural updates without using a reference at inference."""
    from .joint_affine import project_affine_candidate
    from .spatial_limits import allowed_range, maximize_window_ssim

    device = cfg['device']
    kernel = window(device)
    rng = np.random.default_rng(cfg['seed'])
    cap = cfg['cap_dn']/255.
    detail_only = cfg.get('student_detail_objective',False)
    training = []
    for seed in cfg['training_seeds']:
        cases = bank(model,bias,development,'train',seed,('case0','case1'))
        for condition, samples in cases.items():
            for truth, raw, bias_estimate, prior, _, support in samples:
                width = cfg['teacher_crop_width']
                offset = int(rng.integers(0,max(1,truth.size(-1)-width+1)))
                span = slice(offset,offset+width)
                truth, raw, bias_estimate, prior, support = (x[...,span].to(device) for x in
                                                            (truth,raw,bias_estimate,prior,support))
                if not support.any():
                    continue
                base = prior.clamp(0,1)
                lower, upper = allowed_range(base,support,cap)
                def detail_projection(value):
                    return project_affine_candidate(value,base,support,1.,cap,'joint_centered')
                initial = detail_projection(truth) if detail_only else truth.clamp(min=lower,max=upper)
                projector = detail_projection if detail_only else None
                structural = maximize_window_ssim(truth,lower,upper,kernel,ssim_factors,
                                                   steps=cfg['teacher_steps'],project=projector)
                target = torch.lerp(initial,structural,cfg['teacher_share'])
                training.append(tuple(x.cpu() for x in (truth,raw,bias_estimate,prior,support,target)))
            print(f'Projected targets prepared {seed} {condition} ({len(samples)} frames)',flush=True)
    if not training:
        raise ValueError('No training crop has permitted pixels for a projected target')
    parameters = [p for p in model.student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=cfg['learning_rate'])
    batch_size = cfg['batch_size']
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses = []
        ordering = rng.permutation(len(training))
        for start in range(0,len(training),batch_size):
            batch = (training[index] for index in ordering[start:start+batch_size])
            truth, raw, bias_estimate, prior, support, target = (torch.cat(values).to(device)
                                                                for values in zip(*batch,strict=True))
            kind = 'student_detail' if detail_only else 'student_full'
            output = model(raw,bias_estimate,prior,support,1.,kind).clamp(0,1)
            deviation = ((output-target)*255).square()
            error = (output-truth)*255
            light, structure = ssim_factors(output,truth,kernel)
            priority = support
            if detail_only:
                original = torch.mul(*ssim_factors(prior.clamp(0,1),truth,kernel))
                priority = support*(1+((1-original)*70).clamp(0,3))
            loss = (deviation*priority).sum()/priority.sum().clamp_min(1)
            loss += .3*error.square().mean()+cfg['loss']['ssim']*(1-(light*structure).mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'Projected restoration training {epoch}/{cfg["epochs"]} loss {np.mean(losses):.6f}',flush=True)
        yield epoch


def train_paired_student(model, bias, development, cfg):
    """Use opposite simulated offsets and gains on one training scene."""
    device = cfg['device']
    kernel = window(device)
    rng = np.random.default_rng(cfg['seed'])
    training = []
    for seed in cfg['training_seeds']:
        cases = bank(model,bias,development,'train',seed,('case0','case1'))
        samples = [row for group in cases.values() for row in group]
        for truth, raw, bias_a, prior_a, _, support_a, gain, offset in samples:
            raw_b = quantize(truth*(2-gain)-offset)
            _,_,bias_b,prior_b,_,support_b = example(model,bias,truth.to(device),raw_b.to(device))
            width = cfg['paired_crop_width']
            start = int(rng.integers(0,max(1,truth.size(-1)-width+1)))
            slot = slice(start,start+width)
            values = (truth,raw,bias_a,prior_a,support_a,raw_b,bias_b,prior_b,support_b)
            training.append(tuple(value[...,slot].cpu().contiguous() for value in values))
        print(f'Antithetic pairs prepared {seed} ({len(samples)} frames)',flush=True)

    parameters = [value for value in model.student.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=cfg['learning_rate'])
    batch_size = cfg['batch_size']
    weights = cfg['loss']
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses = []
        ordering = rng.permutation(len(training))
        for start in range(0,len(training),batch_size):
            batch = (training[index] for index in ordering[start:start+batch_size])
            truth, raw_a, bias_a, prior_a, support_a, raw_b, bias_b, prior_b, support_b = (
                torch.cat(values).to(device) for values in zip(*batch,strict=True))
            outputs = [model(raw, estimate, prior, support, 1., 'student_full').clamp(0,1)
                       for raw,estimate,prior,support in ((raw_a,bias_a,prior_a,support_a),(raw_b,bias_b,prior_b,support_b))]
            costs = []
            for output,prior in zip(outputs,(prior_a,prior_b),strict=True):
                error = (output-truth)*255
                light,structure = ssim_factors(output,truth,kernel)
                extra = (error.abs()-((prior.clamp(0,1)-truth)*255).abs()-1.5).clamp_min(0)
                costs.append(error.square().mean()+weights['ssim']*(1-(light*structure).mean())
                             +weights['risk']*extra.square().mean())
            common = support_a & support_b & (raw_a > 1/255) & (raw_a < 254/255) & (raw_b > 1/255) & (raw_b < 254/255)
            count = common.sum(dim=-2,keepdim=True)
            difference = (outputs[0]-outputs[1])*255
            level = (difference*common).sum(dim=-2,keepdim=True)/count.clamp_min(1)
            visible = count >= .25*truth.size(-2)
            level_loss = (level.square()*visible).sum()/visible.sum().clamp_min(1)
            detail_loss = ((difference-level).square()*common).sum()/common.sum().clamp_min(1)
            loss = (costs[0]+costs[1])*.5 + weights['pair_level']*level_loss + weights['pair_detail']*detail_loss
            if not loss.requires_grad:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
            optimizer.step()
            losses.append([float(value.detach()) for value in (loss,level_loss,detail_loss)])
        if not losses:
            raise ValueError('No paired training batch has permitted pixels')
        total,level,detail = np.mean(losses,axis=0)
        print(f'Antithetic restoration training {epoch}/{cfg["epochs"]} loss {total:.6f} '
              f'level {level:.6f} detail {detail:.6f}',flush=True)
        yield epoch


def train_gradient_student(model,bias,development,cfg):
    """Fit horizontal guidance to gradients of the feasible supervised image."""
    from .spatial_limits import allowed_range, maximize_window_ssim, structural_opportunity

    device = cfg['device']
    rng = np.random.default_rng(cfg['seed'])
    cap = cfg['cap_dn']/255.
    reconstruction = cfg.get('train_gradient_reconstruction',False)
    calibrate_gain = cfg.get('calibrated_specialist',False)
    calibrate_center = cfg.get('calibrated_center',False)
    teacher_share = cfg.get('gradient_structural_teacher',0.)
    opportunity_mix = cfg.get('gradient_opportunity_mix',0.)
    fixed_point_weight = cfg['loss'].get('solver_fixed_point',0.)
    column_teacher_weight = cfg['loss'].get('short_column_teacher',0.)
    strength = cfg.get('gradient_train_strength',.5)
    deployment = cfg.get('gradient_deployment_training',False)
    deployment_kind = cfg.get('gradient_deployment_kind','learned_level_conserve')
    if deployment and (not reconstruction or fixed_point_weight):
        raise ValueError('Deployment training requires final-output supervision without a separate solver target')
    kernel = window(device) if reconstruction or teacher_share or opportunity_mix else None
    if column_teacher_weight:
        from .column_moment import readable_column_bands, supported_short_teacher
    records = []
    for seed in cfg['training_seeds']:
        training_cases = ('case1',) if cfg.get('mixed_training_only') else ('case0','case1')
        cases = bank(model,bias,development,'train',seed,training_cases)
        for case,samples in cases.items():
            accepted_moments = 0
            for sample in samples:
                truth,raw,estimate,prior,_,support = sample[:6]
                raw,prior,support = (item.to(device) for item in (raw,prior,support))
                with torch.no_grad():
                    decoded,gain,_,active,_ = model.affine_graph_proposal(raw,prior,support,'graph_frozen_affine')
                width = cfg['gradient_crop_width']
                offset = int(rng.integers(0,max(1,truth.size(-1)-width+1)))
                crop = slice(offset,offset+width)
                parts=(truth,raw,estimate,prior,support,decoded,gain,active)
                if calibrate_gain:
                    parts=(*parts,sample[6])
                if calibrate_center:
                    parts=(*parts,sample[7])
                record = tuple(value[...,crop].cpu().contiguous() for value in parts)
                if teacher_share:
                    clean_crop,base_crop,active_crop = (record[i].to(device) for i in (0,3,4))
                    lower,upper = allowed_range(base_crop.clamp(0,1),active_crop,cap)
                    projected = clean_crop.clamp(min=lower,max=upper)
                    structural = maximize_window_ssim(clean_crop,lower,upper,kernel,ssim_factors,
                                                      steps=cfg['gradient_teacher_steps'])
                    teacher = torch.lerp(projected,structural,teacher_share)
                    record = (*record,teacher.cpu().contiguous())
                if column_teacher_weight:
                    clean_crop,raw_crop,estimate_crop,base_crop,active_crop = (record[i].to(device) for i in range(5))
                    with torch.no_grad():
                        anchor = model(raw_crop,estimate_crop,base_crop,active_crop,.5,'learned_level_conserve')
                        _,eligible = readable_column_bands(raw_crop,active_crop)
                        ideal = supported_short_teacher(anchor,base_crop,clean_crop,active_crop,eligible,
                                                       cap,kernel,ssim_factors,cfg['loss']['ssim'])
                        accepted_moments += int(not torch.equal(ideal,anchor.clamp(0,1)))
                        moment = (ideal*active_crop).sum(dim=-2,keepdim=True)
                    record = (*record,moment.cpu().contiguous())
                records.append(record)
            print(f'Horizontal guidance cached {seed} {case} ({len(samples)} frames)',flush=True)
            if column_teacher_weight:
                print(f'Short column teacher {seed} {case}: {accepted_moments}/{len(samples)} improved targets',flush=True)
    parameters=list(model.gradient_student.parameters())
    if cfg.get('axial_calibration'):
        parameters.extend(model.axial_readout.parameters())
    elif calibrate_gain:
        parameters.extend(model.gain_specialist.parameters())
    if calibrate_center and not cfg.get('axial_calibration'):
        parameters.extend(model.offset_specialist.parameters())
    if cfg.get('gradient_screen'):
        parameters.extend(model.screen_adapter.parameters())
    if cfg.get('gradient_column_moment'):
        parameters.extend(model.column_moment.parameters())
    parameters = [parameter for parameter in parameters if parameter.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=cfg['learning_rate'])
    batch_size=cfg['batch_size']
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses=[]
        ordering=rng.permutation(len(records))
        for start in range(0,len(records),batch_size):
            rows=(records[index] for index in ordering[start:start+batch_size])
            batch=tuple(torch.cat(values).to(device) for values in zip(*rows,strict=True))
            truth,raw,estimate,prior,support,decoded,gain,active=batch[:8]
            base=prior.clamp(0,1)
            if calibrate_gain:
                decoded,gain,active=model.specialist_readout(raw,base,support)
            lower,upper=allowed_range(base,support,cap)
            target_image = batch[-1-int(bool(column_teacher_weight))] if teacher_share else truth.clamp(min=lower,max=upper)
            target = (target_image-base).diff(dim=-1)
            pixel_weight = None
            if opportunity_mix:
                window_weight,pixel_weight = structural_opportunity(base,target_image,truth,kernel,ssim_factors)
            if deployment:
                output = model(raw,estimate,prior,support,.5,deployment_kind)
                predicted = target if cfg.get('gradient_column_moment') else model.gradient_student(
                    raw,base,decoded,estimate,support,cap)
            elif reconstruction:
                fixed_point = (target_image-base)/strength if fixed_point_weight else None
                output,predicted = model.gradient_reconstruction(raw,estimate,prior,support,
                                                                  strength,learned=True,fixed_point_at=fixed_point,
                                                                  readout=(decoded,gain,active),
                                                                  use_level=cfg.get('column_guidance',False))
                if fixed_point_weight:
                    predicted,fixed_point_residual = predicted
            else:
                predicted=model.gradient_student(raw,base,decoded,estimate,support,cap)
            touched=support[...,1:] | support[...,:-1]
            edge_weight = touched
            if pixel_weight is not None:
                adjacent = .5*(pixel_weight[...,1:]+pixel_weight[...,:-1])
                edge_weight = touched*(1+opportunity_mix*(adjacent-1))
            loss_map=F.smooth_l1_loss(predicted*255,target*255,beta=1.5,reduction='none')
            loss=(loss_map*edge_weight).sum()/edge_weight.sum().clamp_min(1)
            if reconstruction:
                error = (output.clamp(0,1)-truth)*255
                light,structure = ssim_factors(output.clamp(0,1),truth,kernel)
                weights = cfg['loss']
                extra = (error.abs()-((base-truth)*255).abs()-1.5).clamp_min(0)
                structure_loss = 1-(light*structure).mean()
                if opportunity_mix:
                    structure_error = 1-light*structure
                    focused = (structure_error*window_weight).sum()/window_weight.sum()
                    structure_loss = torch.lerp(structure_loss,focused,opportunity_mix)
                loss = (weights['edge']*loss + error.square().mean() + weights['ssim']*structure_loss
                        + weights['risk']*extra.square().mean())
                if fixed_point_weight:
                    loss += fixed_point_weight*(fixed_point_residual*255).square().sum()/support.sum().clamp_min(1)
                if teacher_share:
                    mismatch = ((output.clamp(0,1)-target_image)*255).square()
                    confidence = support if pixel_weight is None else support*(1+opportunity_mix*(pixel_weight-1))
                    loss += weights['structural_teacher']*(mismatch*confidence).sum()/confidence.sum().clamp_min(1)
                if column_teacher_weight:
                    mass = support.sum(dim=-2,keepdim=True)
                    means = (output.clamp(0,1)*support).sum(dim=-2,keepdim=True)
                    mismatch = ((means-batch[-1])*255/mass.clamp_min(1)).square()
                    loss += column_teacher_weight*(mismatch*(mass>0)).sum()/(mass>0).sum().clamp_min(1)
                if weights.get('column'):
                    count = support.sum(dim=-2,keepdim=True)
                    eligible = count >= .25*truth.size(-2)
                    error_level = (error*support).sum(dim=-2,keepdim=True)/count.clamp_min(1)
                    short_cost = (error_level.square()*eligible).sum()/eligible.sum().clamp_min(1)
                    long_cost = long_columns(error_level*eligible).square().mean()
                    loss += weights['column']*(short_cost+long_cost)
                if calibrate_gain:
                    measured = active.any(dim=-2,keepdim=True)
                    gain_error = ((gain-batch[8])*100).square()
                    loss += weights['gain']*(gain_error*measured).sum()/measured.sum().clamp_min(1)
                if calibrate_center:
                    count = active.sum(dim=-2,keepdim=True)
                    measured = count >= .25*truth.size(-2)
                    pivot = (base*active).sum(dim=-2,keepdim=True)/count.clamp_min(1)
                    estimated_offset = ((raw+.5/255)/gain-decoded)[...,:1,:]
                    error_center = (gain*(pivot+estimated_offset)-(batch[8]*pivot+batch[9]))*255
                    loss += weights['center']*(error_center.square()*measured).sum()/measured.sum().clamp_min(1)
            if not loss.requires_grad:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        if not losses:
            raise ValueError('No training batch reached the permitted correction')
        objective = 'reconstruction loss' if reconstruction else 'edge loss'
        print(f'Horizontal guidance training {epoch}/{cfg["epochs"]} {objective} {np.mean(losses):.6f}',flush=True)
        yield epoch


def train_clean_scene_prior(model,development,cfg):
    """Train only on clean source images with fresh noise each optimizer batch."""
    clean = load_development(development,'train','cpu')
    if cfg.get('author_training_manifest'):
        from .author_training import samples

        path = Path(cfg['author_training_manifest'])
        if digest(path) != cfg['author_training_manifest_sha256']:
            raise ValueError('Audited scene prior training manifest changed')
        extra = samples(path,cfg['author_supplement_count'],cfg['seed'],'cpu')
        clean = torch.cat((clean,extra))
    device = cfg['device']
    generator = torch.Generator(device=device).manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    height,width = cfg['prior_crop']
    batch_size = cfg['batch_size']
    parameters = list(model.scene_prior.parameters())
    optimizer = torch.optim.AdamW(parameters,lr=cfg['learning_rate'])
    print(f'Clean scene prior verified {len(clean)} clean training frames',flush=True)
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses=[]
        indices=rng.permutation(len(clean))
        for start in range(0,len(clean),batch_size):
            patches=[]
            for position in indices[start:start+batch_size]:
                image=clean[position]
                y=int(rng.integers(0,max(1,image.size(-2)-height+1)))
                x=int(rng.integers(0,max(1,image.size(-1)-width+1)))
                patches.append(image[...,y:y+height,x:x+width])
            target=torch.stack(patches).to(device)
            shape=(len(target),1,1,1)
            pixel_dn=1.+4.*torch.rand(shape,device=device,generator=generator)
            column_dn=1.+6.*torch.rand(shape,device=device,generator=generator)
            pixel=torch.randn(target.shape,device=device,generator=generator)
            column=torch.randn((len(target),1,1,target.size(-1)),device=device,generator=generator)
            simulated=target+(pixel*pixel_dn+column*column_dn)/255.
            restored=model.scene_prior(simulated,pixel_dn,column_dn)
            loss=((restored-target)*255).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'Clean scene prior training {epoch}/{cfg["epochs"]} loss {np.mean(losses):.6f}',flush=True)
        yield epoch


@torch.no_grad()
def gain_consistency_diagnostic(panel, device, *, evaluate_contrast=False):
    from .sensor_gradient import column_gain_evidence, gain_contrast_evidence

    report = {}
    for seed, groups in panel.items():
        results = {}
        for case in ('case0', 'case1'):
            rows = []
            for _, observed, _, prior, _, support in groups[case]:
                args = (observed.to(device), prior.to(device), support.to(device))
                evidence = column_gain_evidence(*args)
                if evaluate_contrast:
                    evidence['detector_contrast_floor'] = float(gain_contrast_evidence(*args))
                rows.append(evidence)
            results[case] = rows
        paired = zip(results['case0'], results['case1'], strict=True)
        report[str(seed)] = {
            'per_image': results,
            'mixed_higher_coherence': sum(b['coherent_gain_rms'] > a['coherent_gain_rms'] for a, b in paired),
        }
    return report


@torch.no_grad()
def joint_affine_diagnostic(panel, device, cap):
    from .joint_affine import project_affine_candidate

    kernel = window(device)
    report = {}
    for seed, groups in panel.items():
        report[str(seed)] = {}
        for index, case in enumerate(('case0', 'case1')):
            group = groups[case]
            clean = torch.cat([sample[0] for sample in group]).to(device)
            observed, offset, gain = perturb(clean, case, np.random.default_rng(seed + index))
            if not torch.equal(observed.cpu(), torch.cat([sample[1] for sample in group])):
                raise ValueError('The joint diagnostic must match the frozen development perturbation')
            rows = []
            for frame, sample in enumerate(group):
                truth, raw, bias, prior, enabled, support = (value.to(device) for value in sample)
                decoded = (raw + .5/255 - offset[frame:frame+1, None, None, :]) / (
                    1 + gain[frame:frame+1, None, None, :])
                active = support & (raw > 1/255) & (raw < 254/255)
                masks = reference_masks(truth)
                proposals = {'base': prior}
                for kind in ('joint_full', 'joint_level', 'joint_centered'):
                    for scale in (.25, 1.):
                        proposals[f'known_{kind}_{scale:g}'] = project_affine_candidate(
                            decoded, prior, active, scale, cap, kind)
                rows.append({kind:{**statistics(truth, result, bias, masks, enabled, kernel),
                                   **radiometric_components(result, truth, spectrum=True)}
                             for kind,result in proposals.items()})
            report[str(seed)][case] = summarize(rows)
    return report


@torch.no_grad()
def joint_offset_diagnostic(model, panel, device):
    """Measure offset error against clean development frames on eligible columns."""
    report = {}
    for seed, groups in panel.items():
        report[str(seed)] = {}
        for case in ('case0', 'case1'):
            rows = []
            for sample in groups[case]:
                truth, raw, _, prior, _, support = (value.to(device) for value in sample)
                decoded, offset, active = model.estimate_affine(raw, prior, support)
                count = active.sum(-2, keepdim=True)
                eligible = count > 0
                target = ((decoded-truth) * active).sum(-2, keepdim=True) / count.clamp_min(1)
                valid = (raw > 1/255) & (raw < 254/255)
                median = torch.nanmedian((decoded-prior.clamp(0, 1)).masked_fill(~valid, float('nan')),
                                         dim=-2, keepdim=True).values.nan_to_num()
                learned_error = ((offset-target)*255) * eligible
                median_error = ((median-target)*255) * eligible
                rows.append({
                    'eligible_columns': int(eligible.sum()),
                    'learned_squared_error_dn2': float(learned_error.square().sum()),
                    'median_squared_error_dn2': float(median_error.square().sum()),
                    'learned_long_mse_dn2': float(long_columns(learned_error).square().mean()),
                    'median_long_mse_dn2': float(long_columns(median_error).square().mean()),
                })
            columns = sum(row['eligible_columns'] for row in rows)
            report[str(seed)][case] = {
                'learned_rmse_dn': float(np.sqrt(sum(row['learned_squared_error_dn2'] for row in rows)/max(1, columns))),
                'median_rmse_dn': float(np.sqrt(sum(row['median_squared_error_dn2'] for row in rows)/max(1, columns))),
                'learned_long_mse_dn2': float(np.mean([row['learned_long_mse_dn2'] for row in rows])),
                'median_long_mse_dn2': float(np.mean([row['median_long_mse_dn2'] for row in rows])),
            }
    return report


@torch.no_grad()
def affine_identifiability_diagnostic(panel, device, cap, model=None):
    """Test supplied synthetic gains on development data only, with no oracle inference path."""
    from .sensor_gradient import recover_native_affine_detail

    kernel = window(device)
    report = {}
    for seed, groups in panel.items():
        report[str(seed)] = {}
        for index, case in enumerate(('case0', 'case1')):
            group = groups[case]
            clean = torch.cat([sample[0] for sample in group]).to(device)
            observed, _, gain = perturb(clean, case, np.random.default_rng(seed + index))
            if not torch.equal(observed.cpu(), torch.cat([sample[1] for sample in group])):
                raise ValueError('The synthetic oracle must match the frozen development perturbation')
            rows = []
            calibrations = []
            for frame, sample in enumerate(group):
                truth, raw, bias, prior, enabled, support = (value.to(device) for value in sample)
                masks = reference_masks(truth)
                proposals = {'base': prior}
                true_gain = 1 + gain[frame:frame+1, None, None, :]
                for scale in (.25, 1.):
                    proposals[f'known_gain_{scale:g}'] = recover_native_affine_detail(
                        raw, prior, support, scale, cap, column_gain=true_gain)
                if model is not None:
                    estimated = model.native_gain(raw, prior)
                    columns = support.any(-2, keepdim=True)
                    count = columns.sum().clamp_min(1)
                    calibrations.append([float(((estimated-true_gain).square()*columns).sum()/count),
                                         float(((1-true_gain).square()*columns).sum()/count)])
                rows.append({name: {**statistics(truth, restored, bias, masks, enabled, kernel),
                                    **radiometric_components(restored, truth, spectrum=True)}
                             for name, restored in proposals.items()})
            report[str(seed)][case] = summarize(rows)
            if calibrations:
                estimate_rmse, unit_rmse = np.sqrt(np.mean(calibrations, axis=0))
                report[str(seed)][case]['gain_calibration'] = {'learned_rmse':float(estimate_rmse),
                                                              'unit_rmse':float(unit_rmse)}
    return report


@torch.no_grad()
def paired_reference_diagnostic(model, panel, source):
    checkpoint = source / 'weights/mean.pt'
    if digest(checkpoint) != load(source / 'decision_metrics.json')['sha256']:
        raise ValueError('Paired reference control weights changed')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    before = deepcopy(model.adapted.parent.anchor).eval()
    prefix = 'adapted.parent.anchor.'
    before.load_state_dict({key.removeprefix(prefix): value for key, value in payload['state'].items()
                            if key.startswith(prefix)}, strict=True)
    anchors = {'before_pair_training': before, 'after_pair_training': model.adapted.parent.anchor}
    report = {}
    for seed, groups in panel.items():
        totals = {name: [] for name in anchors}
        for additive, mixed in zip(groups['case0'], groups['case1'], strict=True):
            if not torch.equal(additive[0], mixed[0]):
                raise ValueError('Paired development perturbations must share a clean scene')
            device = model.cfg['device']
            scene = additive[0].to(device)
            observed = torch.cat((additive[1], mixed[1])).to(device)
            for name, anchor in anchors.items():
                first, second = anchor(observed).chunk(2)
                disagreement = ((first - second) * 255).square().mean()
                residual = ((first + second) * .5 - anchor.pool(scene)) * 255
                long_residual = long_columns(residual.mean(-2, keepdim=True)).square().mean()
                totals[name].append([float(disagreement), float(residual.square().mean()), float(long_residual)])
        names = ('counterfactual_disagreement_mse_dn2', 'shared_scene_mse_dn2', 'long_column_mse_dn2')
        report[str(seed)] = {name: dict(zip(names, np.mean(rows, axis=0).tolist(), strict=True))
                             for name, rows in totals.items()}
    return report


def fit(root, run, cfg):
    torch.manual_seed(cfg['seed'])
    model, bias, development, inputs = frozen(root, cfg)
    if cfg.get('spectral_column_prior') and not cfg.get('replay_round'):
        clean = load_development(development, 'train', cfg['device'])
        if cfg.get('author_training_manifest'):
            from .author_training import samples
            source = Path(cfg['author_training_manifest'])
            if digest(source) != cfg['author_training_manifest_sha256']:
                raise ValueError('Spectral covariance training source changed')
            clean = torch.cat((clean, samples(source,cfg['author_supplement_count'],cfg['seed'],cfg['device'])))
        model.spectral_prior.fit(clean)
        print(f'{root.name} fit spectral scene covariance on {len(clean)} audited clean training frames', flush=True)
    if cfg.get('spectral_residual_prior') and not cfg.get('replay_round'):
        predictors, targets = [], []
        with torch.no_grad():
            for seed in cfg['spectral_training_seeds']:
                scenes = bank(model,bias,development,'train',seed,('case0','case1'))
                for group in scenes.values():
                    for sample in group:
                        clean, observed, _, prior, _, support = (value.to(cfg['device']) for value in sample)
                        decoded, offset, active = model.estimate_affine(observed, prior, support)
                        valid = (observed > 1/255) & (observed < 254/255)
                        features, usable = model.spectral_residual.features(decoded, prior.clamp(0,1), valid, offset)
                        active = active & usable
                        count = active.sum(-2, keepdim=True)
                        target = ((clean-prior.clamp(0,1))*active).sum(-2, keepdim=True)/count.clamp_min(1)
                        predictors.append(features)
                        targets.append(target[:, 0, 0, :])
            model.spectral_residual.fit(torch.cat(predictors), torch.cat(targets))
        print(f'{root.name} fit supervised spectral residual on {len(predictors)} audited training pairs', flush=True)
    validation = {seed:bank(model,bias,development,'validation',seed,('case0','case1','clean') if i == 0 else ('case0','case1'))
                  for i,seed in enumerate(cfg['validation_seeds'])}
    for item in cfg.get('stress_validation', []):
        seed = item['seed']
        if seed in validation:
            raise ValueError('Stress validation must use a separate registered seed')
        validation[seed] = bank(model, bias, development, 'validation', seed, ('case0','case1'), stress=item['sigmas'])
    checkpoint = run / 'weights/mean.pt'
    history, best = [], None

    def check(epoch, option, *, control=False):
        nonlocal best
        outcome = validate(model, validation, option)
        entry = {'epoch':epoch,'option':option,'control':control, 'rank':outcome['rank'],'panel':outcome['panel']}
        history.append(entry)
        print(f'{root.name} validation {entry}', flush=True)
        if not control and (best is None or outcome['rank'] > best):
            best=outcome['rank']
            save_checkpoint({'state':model.state_dict(),'option':option,'epoch':epoch,'config':cfg},checkpoint)

    if cfg.get('warm_round') and not cfg.get('replay_round'):
        source = root / 'rounds' / cfg['warm_round']
        warm = source / 'weights/mean.pt'
        if digest(warm) != load(source/'decision_metrics.json')['sha256']:
            raise ValueError('Warm-start checkpoint changed')
        state = torch.load(warm,map_location='cpu',weights_only=True)['state']
        if cfg.get('high_gain_specialist'):
            reference_keys = {f'gradient_reference.{name}' for name in model.gradient_reference.state_dict()}
            reference_state = {key.replace('gradient_student.','gradient_reference.',1):value
                               for key,value in state.items() if key.startswith('gradient_student.')}
            state = {**{key:reference_state[key] for key in reference_keys & reference_state.keys()},**state}
        if cfg.get('calibrated_specialist'):
            for key,value in model.state_dict().items():
                if key.startswith(('gain_specialist.','offset_specialist.','axial_readout.')) and key not in state:
                    state[key] = value
        if cfg.get('column_guidance'):
            for key,value in model.state_dict().items():
                if key.startswith('gradient_student.level_head.') and key not in state:
                    state[key] = value
        if cfg.get('gradient_scene_context'):
            for key,value in model.state_dict().items():
                if key.startswith('gradient_student.scene_context.') and key not in state:
                    state[key] = value
        if cfg.get('gradient_vertical_residual'):
            for key,value in model.state_dict().items():
                if key.startswith('gradient_student.vertical_residual.') and key not in state:
                    state[key] = value
        if cfg.get('gradient_screen'):
            for key,value in model.state_dict().items():
                if key.startswith('screen_adapter.') and key not in state:
                    state[key] = value
        if cfg.get('gradient_column_moment'):
            for key,value in model.state_dict().items():
                if key.startswith('column_moment.') and key not in state:
                    state[key] = value
        if cfg.get('invariant_geometry'):
            key = 'blind_context.stem.0.weight'
            original = state[key]
            expected = model.blind_context.stem[0].in_channels
            if original.size(1) < expected:
                state[key] = F.pad(original,(0,0,0,0,0,expected-original.size(1)))
        if cfg.get('gain_neighbor_evidence'):
            key = 'native_gain.stem.weight'
            original = state[key]
            expected = model.native_gain.stem.weight.shape[1]
            if original.size(1) < expected:
                state[key] = F.pad(original, (0, 0, 0, expected - original.size(1)))
        if cfg.get('joint_offset_neighbor_context'):
            key = 'offset_model.stem.weight'
            original = state[key]
            expected = model.offset_model.stem.weight.shape[1]
            if original.size(1) < expected:
                state[key] = F.pad(original, (0, 0, 0, expected - original.size(1)))
        model.load_state_dict(state,strict=True)

    if cfg.get('replay_round'):
        run_from = root / 'rounds' / cfg['replay_round']
        old = run_from / 'weights/mean.pt'
        if digest(old) != load(run_from / 'decision_metrics.json')['sha256']:
            raise ValueError('RF14 replay checkpoint changed')
        frozen_state = torch.load(old,map_location='cpu',weights_only=True)
        state = frozen_state['state']
        if cfg.get('gain_aux_detail_round'):
            extra = {key:value for key,value in model.state_dict().items() if key.startswith('gain_aux_detail.')}
            state = {**extra, **state}
        model.load_state_dict(state,strict=True)
        for option in cfg['options']:
            check(frozen_state['epoch'],option,control=option.get('control',False))
    elif cfg.get('physical_restore'):
        from .physical_training import train_physical
        for epoch in train_physical(model,development,cfg):
            if epoch%cfg['validate_every']==0 or epoch==cfg['epochs']:
                for option in cfg['options']:
                    check(epoch,option)
    elif cfg.get('reflection_selector'):
        for option in cfg.get('initial_controls', []):
            check(0, option, control=True)
        for epoch in train_reflection_selector(model, bias, development, cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch, option)
    elif cfg.get('stress_affine_calibration'):
        for option in cfg.get('initial_controls', []):
            check(0, option, control=True)
        for epoch in train_stress_calibration(model, bias, development, cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch, option)
    elif cfg.get('blind_context_calibration'):
        for option in cfg.get('initial_controls', []):
            check(0, option, control=True)
        for epoch in train_blind_context(model, bias, development, cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch, option)
    elif cfg.get('paired_student'):
        for option in cfg.get('initial_controls', []):
            check(0,option,control=True)
        for epoch in train_paired_student(model,bias,development,cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch,option)
    elif cfg.get('gradient_student'):
        for option in cfg.get('initial_controls', []):
            check(0,option,control=True)
        for epoch in train_gradient_student(model,bias,development,cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch,option)
    elif cfg.get('clean_scene_prior'):
        for option in cfg.get('initial_controls', []):
            check(0,option,control=True)
        for epoch in train_clean_scene_prior(model,development,cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch,option)
    elif cfg.get('projected_student'):
        for epoch in train_projected_student(model,bias,development,cfg):
            if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
                for option in cfg['options']:
                    check(epoch,option)
    elif cfg.get('diagnostic_only'):
        for option in cfg['options']:
            check(0, option, control=option.get('control', False))
    else:
        for option in cfg.get('initial_controls', []):
            check(0, option, control=True)
        paired_scene = cfg.get('paired_scene', False)
        paired_detail_weight = cfg['loss'].get('paired_detail', 0.)
        paired_offset_weight = cfg['loss'].get('paired_offset', 0.)
        paired_offset_data = bool(paired_offset_weight or cfg.get('paired_offset_control'))
        if paired_scene and not (cfg.get('joint_refine') and cfg.get('balanced')):
            raise ValueError('Paired reference training requires balanced joint-refinement batches')
        if paired_detail_weight and not (cfg.get('anchored_detail') and cfg.get('balanced')):
            raise ValueError('Paired detail training requires balanced batches on a frozen column baseline')
        if paired_detail_weight:
            from .context_residual import paired_detail_disagreement
        if paired_offset_data:
            if not (cfg.get('joint_bias_calibration') and cfg.get('balanced')):
                raise ValueError('Paired offset training requires balanced joint bias calibration')
        if paired_offset_weight:
            from .joint_affine import paired_offset_disagreement
        training=[]
        for i,seed in enumerate(cfg['training_seeds']):
            cases = ('case0','case1') if i == 0 or cfg.get('balanced') else ('case1',)
            data=bank(model,bias,development,'train',seed,cases)
            if paired_scene or paired_detail_weight or paired_offset_data:
                for additive, combined in zip(data['case0'], data['case1'], strict=True):
                    if not torch.equal(additive[0], combined[0]):
                        raise ValueError('Paired stripe fields require the same clean frame')
                    if paired_scene:
                        training.extend(((*additive, combined[1]), (*combined, additive[1])))
                    else:
                        training.extend(((*additive, *combined[1:4], combined[5]),
                                         (*combined, *additive[1:4], additive[5])))
            else:
                training.extend(row for group in data.values() for row in group)
        optimizer=torch.optim.AdamW((value for value in model.parameters() if value.requires_grad),lr=cfg['learning_rate'])
        rng=np.random.default_rng(cfg['seed'])
        kernel=window(cfg['device'])
        patch = cfg.get('independent_training_patch')
        guarded_strength = cfg.get('guarded_scene_strength')
        train_kind = cfg.get('train_kind', 'learned')
        projected_weight = cfg['loss'].get('projected_detail', 0.)
        train_gain = cfg.get('native_gain_calibration')
        train_bias = cfg.get('joint_bias_calibration')
        train_blind = cfg.get('blind_column_scene')
        if train_gain:
            from .sensor_gradient import recover_native_affine_detail
        if train_bias:
            from .joint_affine import project_affine_candidate
        if projected_weight and not cfg.get('anchored_detail'):
            raise ValueError('Projected detail supervision requires a frozen column baseline')
        if guarded_strength is not None and not (cfg.get('independent_scene') and 0 < guarded_strength <= 1):
            raise ValueError('Guarded scene training requires an independent proposal and positive strength')
        if patch:
            valid_scene = cfg.get('independent_scene') and (guarded_strength is not None or cfg['loss']['risk'] == 0)
            valid_detail = cfg.get('anchored_detail') and not paired_detail_weight
            if not (valid_scene or valid_detail):
                raise ValueError('Training crops require scene supervision or nonpaired anchored details')
            patch_h, patch_w = (patch, patch) if isinstance(patch, int) else patch
        for epoch in range(1,cfg['epochs']+1):
            model.train()
            losses=[]
            for group in np.array_split(rng.permutation(len(training)), max(1,len(training)//cfg['batch_size'])):
                columns=zip(*(training[int(i)] for i in group),strict=True)
                batch = tuple(torch.cat(items).to(cfg['device']) for items in columns)
                if rng.random()<.5:
                    batch = tuple(value.flip((-1,)) for value in batch)
                clean,observed,baseline,prior,_,support = batch[:6]
                if patch:
                    row = int(rng.integers(clean.size(-2) - patch_h + 1))
                    col = int(rng.integers(clean.size(-1) - patch_w + 1))
                    crop = (..., slice(row, row+patch_h), slice(col, col+patch_w))
                    clean, observed, baseline, prior, support = (
                        value[crop] for value in (clean, observed, baseline, prior, support))
                if train_bias:
                    blind = model.blind_scene(observed) if train_blind else None
                    decoded, offset, active = model.estimate_affine(observed, prior, support, blind_reference=blind)
                    output = project_affine_candidate(decoded-offset, prior, active, cfg['joint_train_strength'],
                                                      cfg['cap_dn']/255., train_kind)
                elif train_gain:
                    gain = model.native_gain(observed, prior)
                    output = recover_native_affine_detail(observed, prior, support, 1.,
                                                          cfg['cap_dn']/255., column_gain=gain).clamp(0,1)
                elif guarded_strength is not None:
                    output = model(observed, baseline, prior, support, guarded_strength).clamp(0,1)
                elif cfg.get('independent_scene'):
                    output = model.proposal(observed, clip=not cfg.get('author_scene_backbone'))
                else:
                    output=model(observed,baseline,prior,support,1.,train_kind).clamp(0,1)
                error=(output-clean)*255
                light, texture = ssim_factors(output, clean, kernel)
                structure_loss=1-(light*texture).mean()
                gradient=error.diff(dim=-1).square().mean()+error.diff(dim=-2).square().mean()
                weights=cfg['loss']
                loss=error.square().mean()+weights['ssim']*structure_loss+weights['gradient']*gradient
                if train_gain:
                    loss += weights['gain'] * ((gain - batch[6]) * 100).square().mean()
                if train_bias:
                    with torch.no_grad():
                        count = active.sum(-2, keepdim=True)
                        target_offset = ((decoded-clean)*active).sum(-2, keepdim=True) / count.clamp_min(1)
                        visible = count > 0
                    loss += weights['bias'] * (((offset-target_offset)*255).square()*visible).sum() / (
                        visible.sum().clamp_min(1))
                    if train_blind:
                        scene, covered = blind
                        difference = (vertical_average(scene, 5) - vertical_average(clean, 5))*255
                        loss += weights['blind_scene'] * (difference.square()*covered).sum()/covered.sum().clamp_min(1)
                    if paired_offset_weight:
                        other_observed, _, other_prior, other_support = batch[6:]
                        other_decoded, other_offset, other_active = model.estimate_affine(
                            other_observed, other_prior, other_support)
                        loss += paired_offset_weight * paired_offset_disagreement(
                            decoded, offset, other_decoded, other_offset, active & other_active)
                if weights['risk']:
                    risk_base = prior if guarded_strength is not None or cfg.get('anchored_detail') or train_bias else baseline
                    excess=(error.abs()-((risk_base.clamp(0,1)-clean)*255).abs()-1.5).clamp_min(0)
                    loss += weights['risk']*excess.square().mean()
                if cfg.get('level_refine'):
                    level = error.mean(-2,keepdim=True)
                    loss += weights['level'] * level.square().mean() + weights['long'] * long_columns(level).square().mean()
                if (cfg.get('joint_refine') or cfg.get('context_residual')) and not cfg.get('independent_scene'):
                    level = error.mean(-2,keepdim=True)
                    movement = (output-prior.clamp(0,1))*255
                    loss += weights['long']*long_columns(level).square().mean()+weights['identity']*movement.square().mean()
                if cfg.get('independent_scene'):
                    loss += weights['long']*long_columns(error.mean(-2,keepdim=True)).square().mean()
                if projected_weight:
                    with torch.no_grad():
                        base = prior.clamp(0, 1)
                        selected = model.detail_support(observed, support, train_kind)
                        cap = cfg['cap_dn'] / 255
                        target = zero_level_box(clean - base, base, selected, cap)
                    deviation = (output - base - target) * 255
                    loss += projected_weight * ((deviation.square() * selected).sum() / selected.sum().clamp_min(1))
                if paired_scene:
                    loss += model.paired_scene_loss(observed, batch[6], clean)
                if paired_detail_weight:
                    other_observed, other_bias, other_prior, other_support = batch[6:]
                    other = model(other_observed,other_bias,other_prior,other_support,1.,train_kind).clamp(0,1)
                    common = model.detail_support(observed, support, train_kind) & (
                        model.detail_support(other_observed, other_support, train_kind))
                    loss += paired_detail_weight * paired_detail_disagreement(output, other, common)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            print(f'{root.name} training {epoch}/{cfg["epochs"]} loss {np.mean(losses):.6f}',flush=True)
            if epoch%cfg['validate_every']==0 or epoch==cfg['epochs']:
                for option in cfg['options']:
                    check(epoch,option)
    selected=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(selected['state'],strict=True)
    result=validate(model,validation,selected['option'],ceiling=True)
    if result['rank']!=best:
        raise RuntimeError('RF14 frozen checkpoint did not reproduce development rank')
    comparison = {}
    if cfg.get('validation_ascnet'):
        comparison = {'development_ascnet': development_ascnet(validation, inputs, cfg['device'])}
    if cfg.get('author_development_rounds'):
        comparison['author_native_development'] = author_native_development(
            root,development,inputs,cfg['device'],cfg['author_development_rounds'],cfg['author_development_seeds'],
            current=(model,bias),options=cfg.get('author_development_options',()))
    if cfg.get('standalone_diagnostic'):
        from .physical_training import inspect_inversion
        comparison['standalone_diagnostic'] = inspect_inversion(model,validation,cfg['device'])
    if cfg.get('reference_pair_diagnostic_round'):
        source = root / 'rounds' / cfg['reference_pair_diagnostic_round']
        comparison['paired_reference_diagnostic'] = paired_reference_diagnostic(model, validation, source)
    if cfg.get('guarded_reference_diagnostic'):
        comparison['guarded_reference_diagnostic'] = guarded_reference_diagnostic(validation, inputs, cfg['device'])
    if cfg.get('support_headroom_diagnostic'):
        comparison['support_headroom_diagnostic'] = support_headroom_diagnostic(validation, inputs, cfg['device'])
    if cfg.get('acquisition_stress_diagnostic'):
        relevant = ('stress_affine_calibration','blind_context_calibration','projected_student','gradient_student',
                    'clean_scene_prior')
        option = selected['option'] if any(cfg.get(key) for key in relevant) else None
        comparison['acquisition_stress_diagnostic'] = acquisition_stress_diagnostic(model, bias, development, inputs, option)
    if cfg.get('scene_proposal_diagnostic'):
        comparison['scene_proposal_diagnostic'] = scene_proposal_diagnostic(model, validation)
    if cfg.get('reflection_headroom_diagnostic'):
        comparison['reflection_headroom_diagnostic'] = reflection_headroom_diagnostic(model, validation)
    if cfg.get('gain_consistency_diagnostic'):
        comparison['gain_consistency_diagnostic'] = gain_consistency_diagnostic(
            validation, cfg['device'], evaluate_contrast=cfg.get('report_gain_contrast',False))
    if cfg.get('affine_identifiability_diagnostic'):
        comparison['affine_identifiability_diagnostic'] = affine_identifiability_diagnostic(
            validation, cfg['device'], cfg['cap_dn']/255., model=model if cfg.get('native_gain_calibration') else None)
    if cfg.get('joint_affine_diagnostic'):
        comparison['joint_affine_diagnostic'] = joint_affine_diagnostic(validation, cfg['device'], cfg['cap_dn']/255.)
    if cfg.get('joint_offset_diagnostic'):
        comparison['joint_offset_diagnostic'] = joint_offset_diagnostic(model, validation, cfg['device'])
    return {'best':result,'history':history,'sha256':digest(checkpoint),'selected_epoch':selected['epoch'],
            'option':selected['option'],'promotion_candidates':[methods(cfg)[0]] if result['promoted'] else [], **comparison}


@torch.no_grad()
def official(root, run, cfg):
    model,bias,_,inputs=frozen(root,cfg)
    selected=run/'weights/mean.pt'
    choice=load(run/'decision_metrics.json')
    phase=load(root/'phase_status.json')
    decision=load(root/'decisions'/f'after-{phase["rounds"][-1]}.json')
    if digest(selected)!=choice['sha256'] or choice['sha256']!=decision['sha256'] or decision['round']!=run.name:
        raise ValueError('RF14 frozen selection changed')
    checkpoint=torch.load(selected,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['state'],strict=True)
    model.eval()
    base_key = methods(cfg)[1].removesuffix('_off')
    reference=load(root/'reference_pins.json')[base_key]
    archived=root.parents[1]/reference['official']
    if digest(archived)!=reference['official_sha256']:
        raise ValueError('RF13 official comparison changed')
    old=load(archived)
    directory=Path(inputs['ascnet'])
    if digest(directory/'input_manifest.json')!=inputs['official_manifest_sha256'] or old['frozen_inputs']!=inputs:
        raise ValueError('RF14 official data changed')
    official_model=author_ascnet(directory,cfg['device'])
    kernel=window(cfg['device'])
    random=np.random.RandomState(42)
    rows=[]
    leakage=0.
    for item,previous in zip(load_input_manifest(directory)['pairs'],old['per_image'],strict=True):
        truth=read_image(directory/item['clean']['path'],cfg['device'])
        gauss=read_image(directory/item['observed']['path'],cfg['device'])
        regenerated,corruption=generate_author_default(truth,random)
        if item['id']!=previous['id'] or corruption!=previous['degradation']:
            raise ValueError('RF14 official paired input differs from RF13')
        row={'id':item['id'],'degradation':corruption}
        for case,observed in (('archived',gauss),('generated_script',regenerated),('clean',truth)):
            clean_case=case=='clean'
            sample=example(model,bias,truth,observed)
            record,level=sample_scores(model,sample,checkpoint['option'],None if clean_case else kernel,clean_case=clean_case)
            leakage=max(leakage,level)
            if not clean_case:
                prediction=official_model(observed)
                stats=statistics(truth,prediction,sample[2],reference_masks(truth),torch.zeros_like(sample[4]),kernel)
                stats.update(radiometric_components(prediction,truth,spectrum=True))
                light,structure=ssim_factors(prediction.clamp(0,1),truth,kernel)
                stats.update(luminance=float(light.mean()),structure=float(structure.mean()))
                record['ascnet']=stats
                old_candidate = old.get('candidate', f'{base_key}_on')
                for now,then in ((methods(cfg)[1], old_candidate), ('ascnet','ascnet')):
                    for metric,tol in (('psnr',1e-4),('ssim',1e-5)):
                        if abs(record[now]['author_scores'][metric]-previous[case][then]['author_scores'][metric])>=tol:
                            raise ValueError(f'RF14 archived comparison mismatch {case} {item["id"]} {now} {metric}')
            row[case]=record
        rows.append(row)
        print(f'{root.name} official INFRARED {len(rows)}/30',flush=True)
    means={case:summarize([row[case] for row in rows]) for case in ('archived','generated_script','clean')}
    return {'per_image':rows,'means':means,'sha256':choice['sha256'],'clean_exact_frames':len(rows),
            'candidate':methods(cfg)[0],'baseline':methods(cfg)[1],
            'frozen_inputs':inputs,'max_dc_shift':leakage,'option':checkpoint['option']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('fit','test'))
    parser.add_argument('root',type=Path)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root,run=(path.resolve(strict=True) for path in (args.root,args.run))
    if args.output:
        method=fit if args.operation=='fit' else official
        save(args.output,method(root,run,load(run/'config.json')))
    else:
        stage,filename=('training','decision_metrics.json') if args.operation=='fit' else ('test','official_results.json')
        output=launch_job(root,run,stage,'native-detail',['-m','passive_thermal.native_detail_study',args.operation,root,'--run',run])
        save(run/filename,output)


if __name__=='__main__':
    main()
