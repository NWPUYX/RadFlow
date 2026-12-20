"""Run RF09 attribution, validation and one locked official comparison."""

import argparse
from copy import deepcopy
from functools import partial
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .column_correction import digest, load_development, perturb, quantize, sample_patches, window
from .column_cycle import launch_job
from .column_mean import make_column_model, restore_mean
from .gain_eval import reference_masks
from .gain_gate import GainGate, fallback
from .gain_study import frozen_bias, statistics, summarize
from .public_destripe import author_ascnet, generate_author_default, load_input_manifest, read_image
from .run import save_checkpoint
from .study import load, save


def frozen_models(root, device):
    bias, development, inputs = frozen_bias(root, device)
    checkpoint = Path(inputs['rf08_checkpoint'])
    choice = load(Path(inputs['rf08_decision']))
    if digest(checkpoint) != inputs['rf08_sha256'] or choice['sha256'] != inputs['rf08_sha256']:
        raise ValueError('Frozen RF08 gain checkpoint changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    rf08 = GainGate(state['config']).to(device).eval().requires_grad_(False)
    rf08.load_state_dict(state['weights'], strict=True)
    return bias, rf08, choice['best']['chosen']['threshold'], development, inputs


def apply_rf08(model, threshold, observed, bias):
    estimate = model(observed, bias)
    enabled, _ = model.masks(observed, bias, estimate, threshold)
    return fallback(bias, estimate[0], enabled), enabled


@torch.inference_mode()
def validation_data(reference, bias_model, rf08_model, rf08_threshold, cfg):
    clean = load_development(reference, 'validation', cfg['device'])
    cases = {'clean': (clean, torch.zeros_like(clean[:, 0, 0]), torch.zeros_like(clean[:, 0, 0]))}
    for index, name in enumerate(('case0', 'case1')):
        cases[name] = perturb(clean, name, np.random.default_rng(cfg['validation_seed'] + index))
    items = {}
    for name, (observed, injected_bias, injected_gain) in cases.items():
        entries = []
        for index, (x, y) in enumerate(zip(clean.split(1), observed.split(1), strict=True)):
            base = bias_model(y)[0]
            rf08, enabled = apply_rf08(rf08_model, rf08_threshold, y, base)
            entries.append((x, y, base, rf08, enabled, reference_masks(x),
                            injected_bias[index:index+1], injected_gain[index:index+1]))
        items[name] = entries
    return items


@torch.inference_mode()
def attribution(cases):
    report = {}
    for name, entries in cases.items():
        source = {}
        for clean, observed, bias, _, _, masks, injection, gain in entries:
            clean, observed, bias = clean.double(), observed.double(), bias.double()
            err = bias - clean
            level = err.mean(-2, keepdim=True)
            latent = clean * (1 + gain[:, None, None]) + injection[:, None, None]
            quantization = (observed - latent).mean(-2, keepdim=True)
            centered = err - level
            fitted_shift_error = level - quantization
            saturation = ((observed == 0) | (observed == 1)).double().mean(-2, keepdim=True)
            edge_density = masks['vertical_edge'].double().mean(-2, keepdim=True)
            groups = {'all': torch.ones_like(saturation, dtype=torch.bool),
                      'adc_under_1pct': saturation < .01, 'adc_at_least_1pct': saturation >= .01,
                      'edge_under_5pct': edge_density < .05, 'edge_at_least_5pct': edge_density >= .05}
            oracle_dc = err - level + clean
            for group, selected in groups.items():
                acc = source.setdefault(group, dict(columns=0, dc=0., offset_error=0., adc=0.,
                                                    twice_cross=0., ac=0., raw=0., bias_clipped=0., dc_oracle=0.,
                                                    group_level=0., dc_spread=0.))
                count = int(selected.sum())
                if not count:
                    continue
                acc['columns'] += count
                group_level = level[selected].mean()
                acc['group_level'] += float(group_level.square())*count
                acc['dc_spread'] += float((level[selected]-group_level).square().sum())
                for key, values in (('dc', level.square()), ('offset_error', fitted_shift_error.square()),
                                    ('adc', quantization.square()), ('twice_cross', 2*fitted_shift_error*quantization),
                                    ('ac', centered.square().mean(-2, keepdim=True)),
                                    ('raw', err.square().mean(-2, keepdim=True)),
                                    ('bias_clipped', (bias.clamp(0, 1) - clean).square().mean(-2, keepdim=True)),
                                    ('dc_oracle', (oracle_dc.clamp(0, 1) - clean).square().mean(-2, keepdim=True))):
                    acc[key] += float(values[selected].sum())
        report[name] = {}
        for group, values in source.items():
            count = values.pop('columns')
            if not count:
                continue
            components = {key: value / count for key, value in values.items()}
            assert abs(components['raw'] - components['ac'] - components['dc']) < 1e-10
            assert abs(components['dc'] - components['group_level'] - components['dc_spread']) < 1e-10
            assert abs(components['dc']-components['adc']-components['offset_error']-components['twice_cross']) < 1e-10
            oracle = components['dc_oracle']
            report[name][group] = {'columns': count, 'mse_normalized': components,
                                   'dc_fraction_raw': components['dc'] / max(components['raw'], 1e-20),
                                   'oracle_dc_gain_db': 10*math.log10(components['bias_clipped'] / oracle)
                                   if oracle > 1e-15 else None}
    return report


def radiometric_components(image, clean, *, spectrum=False):
    error = image.clamp(0, 1).double() - clean.double()
    offset = error.mean(-2, keepdim=True)
    components = {'clipped_dc_mse': offset.square().mean().item(),
                  'clipped_ac_mse': (error - offset).square().mean().item()}
    if spectrum:
        width = offset.shape[-1]
        energy = torch.fft.rfft(offset, norm='forward').abs().square()
        weights = torch.full_like(energy, 2.)
        weights[..., 0] = 1.
        if width % 2 == 0:
            weights[..., -1] = 1.
        energy = energy*weights
        cutoff = width//32
        components.update(
            frame_dc_mse=energy[...,0].mean().item(),
            long_wave_dc_mse=energy[...,1:cutoff+1].sum(-1).mean().item(),
            short_wave_dc_mse=energy[...,cutoff+1:].sum(-1).mean().item(),
        )
    return components


def crossfit_row_stats(clean, observed, bias, candidate, masks, model, kernel):
    """Score gate on/off using the same weights and frame-level output processing."""
    settings = getattr(model, 'row_crossfit', None)
    if settings is None:
        raise ValueError('Cross-fit reporting requires a row cross-fit refiner')
    verified = settings['verify']
    alternate = partial(model.crossfit_variant, verify=not verified)
    other, _, _ = restore_mean(model, observed, bias, proposal=alternate)
    parent, _, _ = restore_mean(model, observed, bias, proposal=model.frozen_components)
    checked, unchecked = (candidate, other) if verified else (other, candidate)
    frozen_output = parent.clamp(0, 1)
    bias_error = (bias.clamp(0, 1).double() - clean.double()).abs()

    rows = {}
    for name, restored in (('crossfit_parent', parent), ('crossfit_on', checked), ('crossfit_off', unchecked)):
        clipped = restored.clamp(0, 1)
        movement = (clipped - frozen_output).abs()
        changed = movement.amax(dim=-2, keepdim=True) > 1e-7
        rows[name] = statistics(clean, restored, parent, masks, changed, kernel)
        rows[name].update(radiometric_components(restored, clean))
        worsened = (clipped.double() - clean.double()).abs() > bias_error + 2 / 255
        for region in ('low_texture', 'vertical_edge'):
            rows[name][region]['worsened_pixels_vs_bias'] = int((worsened & masks[region]).sum())
    return rows


def row_stats(clean, observed, bias, rf08, rf08_enabled, masks, model, *, kernel=None, ascnet=None):
    candidate, enabled, dc = restore_mean(model, observed, bias)
    rejected = ~enabled.expand_as(bias)
    if not torch.equal(candidate[rejected], bias[rejected]):
        raise RuntimeError('RF09 update changed rejected pixels')
    disabled = torch.zeros_like(enabled)
    result = {
        'bias': statistics(clean, bias, bias, masks, disabled, kernel),
        'rf08': statistics(clean, rf08, bias, masks, rf08_enabled, kernel),
        'rf09': statistics(clean, candidate, bias, masks, enabled, kernel),
    }
    if model.scene is not None:
        result['rf09_dc_only'] = statistics(clean, torch.where(enabled, dc, bias), bias, masks, enabled, kernel)
    if ascnet is not None:
        restored = ascnet(observed)
        result['ascnet'] = statistics(clean, restored, bias, masks, disabled, kernel)
    output = {'bias': bias, 'rf08': rf08, 'rf09': candidate}
    if model.scene is not None:
        output['rf09_dc_only'] = torch.where(enabled, dc, bias)
    if ascnet is not None:
        output['ascnet'] = restored
    spectrum = bool(model.cfg.get('graph_refine') or model.cfg.get('report_dc_spectrum'))
    for name, image in output.items():
        result[name].update(radiometric_components(image, clean, spectrum=spectrum))
    if model.cfg.get('crossfit_report'):
        result.update(crossfit_row_stats(clean, observed, bias, candidate, masks, model, kernel))
    return result


def summarize_mean(rows):
    summary = summarize(rows)
    for method, outcome in summary.items():
        outcome['clipped_dc_mse'] = float(np.mean([item[method]['clipped_dc_mse'] for item in rows]))
        outcome['clipped_ac_mse'] = float(np.mean([item[method]['clipped_ac_mse'] for item in rows]))
        for key in ('frame_dc_mse', 'long_wave_dc_mse', 'short_wave_dc_mse'):
            if key in rows[0][method]:
                outcome[key] = float(np.mean([item[method][key] for item in rows]))
        for region in ('low_texture', 'vertical_edge'):
            pixels = outcome[region]['pixels']
            if pixels and 'worsened_pixels_vs_bias' in rows[0][method][region]:
                count = sum(item[method][region]['worsened_pixels_vs_bias'] for item in rows)
                outcome[region]['worsened_fraction_vs_bias'] = count / pixels
    return summary


@torch.inference_mode()
def validate(model, cases, cfg):
    kernel = window(cfg['device']) if cfg.get('policy_ssim') else None
    means = {name: summarize_mean([row_stats(*entry[:6], model, kernel=kernel if name != 'clean' else None)
                                    for entry in rows]) for name, rows in cases.items()}
    gains = {name: {base: {roi: rows['rf09'][roi]['psnr_pooled'] - rows[base][roi]['psnr_pooled']
                         for roi in ('full', 'low_texture', 'vertical_edge')} for base in ('bias', 'rf08')}
             for name, rows in means.items()}
    checks = cfg['validation_gate']
    clean = means['clean']['rf09']['coverage'] == 0
    protected = min(delta[roi] for name in ('case0', 'case1') for delta in gains[name].values()
                    for roi in ('low_texture', 'vertical_edge'))
    risk = max(means[name]['rf09'][roi]['worsened_fraction'] for name in ('case0', 'case1')
               for roi in ('low_texture', 'vertical_edge'))
    edge = max(means[name]['rf09']['vertical_edge']['horizontal_mae_dn']
               - means[name]['rf08']['vertical_edge']['horizontal_mae_dn'] for name in ('case0', 'case1'))
    improved = min(delta['full'] for name in ('case0','case1') for delta in gains[name].values())
    passed = (clean and protected >= -checks['roi_db_loss_max'] and risk <= checks['roi_worse_max']
              and edge <= checks['edge_gradient_increase_dn'] and improved >= checks['min_full_gain_db'])
    ssim_delta = None
    if kernel is not None:
        ssim_delta = min(means[name]['rf09']['author_scores']['ssim'] - means[name][base]['author_scores']['ssim']
                         for name in ('case0','case1') for base in ('bias','rf08'))
        passed = passed and ssim_delta > 0
    return {'means': means, 'psnr_delta': gains, 'clean_exact': clean, 'worst_roi_db': protected,
            'risk_roi': risk, 'max_edge_gradient_delta_dn': edge, 'min_full_gain_db': improved,
            'min_ssim_gain': ssim_delta, 'promoted': passed}


def sensor_forward(clean, coefficients):
    bias, gain, quadratic, cubic = [value[:, None, None] for value in coefficients]
    return clean * (1 + gain + clean * (quadratic + clean * cubic)) + bias


def training_input(clean, mode, rng, cfg):
    zero = torch.zeros_like(clean[:, 0, 0])
    if mode == 'clean':
        return clean, (zero, zero, zero, zero)
    fraction = cfg.get('polynomial_fraction', 0.)
    polynomial = mode == 'case1' and fraction and rng.random() < fraction
    noise_scale = cfg.get('noise_scale')
    if not polynomial and not noise_scale:
        observed, bias, gain = perturb(clean, mode, rng)
        return observed, (bias, gain, zero, zero)
    shape = clean.shape[0], 4, clean.shape[-1]
    lower, upper = noise_scale or (.01, .08)
    scale = rng.uniform(lower, upper, (*shape[:2], 1))
    coefficients = torch.as_tensor(rng.normal(size=shape)*scale, device=clean.device, dtype=clean.dtype)
    if not polynomial:
        coefficients[:, 2:].zero_()
    if mode == 'case0':
        coefficients[:, 1].zero_()
    parameters = coefficients.unbind(1)
    return quantize(sensor_forward(clean, parameters)), parameters


def local_structure_error(prediction, clean):
    group = torch.cat((prediction, clean, prediction.square(), clean.square(), prediction*clean), dim=1)
    moments = F.avg_pool2d(group, 7, stride=2, padding=3).unbind(1)
    pred_mean, source_mean, pred_square, source_square, product = moments
    variance = pred_square - pred_mean.square() + source_square - source_mean.square()
    covariance = product - pred_mean*source_mean
    luminance = (2*pred_mean*source_mean + .01**2)/(pred_mean.square()+source_mean.square()+.01**2)
    structure = (2*covariance + .03**2)/(variance.clamp_min(0)+.03**2)
    return (1-luminance*structure).mean()


def locked_round(root, name):
    previous = root / 'rounds' / name
    path = previous / 'weights/mean.pt'
    prior = load(previous / 'decision_metrics.json')
    if digest(path) != prior['sha256']:
        raise ValueError(f'Frozen round changed: {name}')
    return torch.load(path, map_location='cpu', weights_only=True), prior['sha256']


def locked_candidate(root, experiment):
    name = experiment['round']
    frozen = experiment.get('recovery_sha256')
    if not frozen:
        return locked_round(root, name)
    directory = root / 'rounds' / name
    path = directory / 'weights/mean-last.pt'
    if digest(path) != frozen:
        raise ValueError(f'Frozen end-of-training candidate changed: {name}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    return {'config': load(directory / 'config.json'), 'epoch': len(state['history']),
            'weights': state.get('averaged', state['weights'])}, frozen


def replay_model(root, cfg, experiment):
    changes = experiment.get('overrides', {})
    if not experiment.get('average'):
        archive = experiment.get('archive_root')
        source_root = (root.parents[1] / archive).resolve(strict=True) if archive else root
        saved, pinned = locked_candidate(source_root, experiment)
        if archive and experiment.get('checkpoint_sha256') != pinned:
            raise ValueError('Imported validation checkpoint differs from the declared SHA256')
        config = {**saved['config'], **changes, 'policy_ssim': True, 'device': cfg['device']}
        model = make_column_model(config).to(cfg['device']).eval()
        model.load_state_dict(saved['weights'], strict=True)
        return model, config, saved['epoch'], pinned
    snapshots = [locked_round(root, name) for name in experiment['average']]
    if len(snapshots) != 2:
        raise ValueError('Averaging test requires exactly two candidates')
    configs = [entry[0]['config'] for entry in snapshots]
    config = {**cfg, **changes, 'policy_ssim': True, 'average_members': configs,
              'unconstrained_scene': any(member.get('unconstrained_scene') for member in configs)}
    model = make_column_model(config).to(cfg['device']).eval()
    for member, (saved, _) in zip(model.members, snapshots, strict=True):
        member.load_state_dict(saved['weights'], strict=True)
    return model, config, 0, [entry[1] for entry in snapshots]


def replay_observations(result):
    scores = {key: result[key] for key in ('min_full_gain_db','min_ssim_gain','worst_roi_db','risk_roi')}
    mixed = result['means']['case1']
    scores['mixed_psnr'] = mixed['rf09']['author_scores']['psnr']
    scores['mixed_dc_mse'] = mixed['rf09']['clipped_dc_mse']
    for key in ('frame_dc_mse', 'long_wave_dc_mse', 'short_wave_dc_mse'):
        if key in mixed['rf09']:
            scores[key] = mixed['rf09'][key]
    if 'crossfit_on' in mixed:
        scores['crossfit'] = {method: {'coverage': mixed[method]['coverage'],
                                     'psnr': mixed[method]['author_scores']['psnr'],
                                     'edge_risk_vs_bias': mixed[method]['vertical_edge'].get('worsened_fraction_vs_bias')}
                              for method in ('crossfit_parent', 'crossfit_on', 'crossfit_off')}
    return scores


def replay_panel(root, run, cfg, cases, stress_cases):
    """Compare frozen finalists with the same scorer before official test access."""
    histories, best = [], None
    checkpoint = run / 'weights/mean.pt'
    for experiment in cfg['replays']:
        name = experiment.get('round') or '+'.join(experiment['average'])
        changes = experiment.get('overrides', {})
        model, config, epoch, pinned = replay_model(root, cfg, experiment)
        fixed = validate(model, cases, config)
        replayed = {str(seed): validate(model, stress, config) for seed, stress in stress_cases.items()}
        validations = [fixed, *replayed.values()]
        fixed_scores = replay_observations(fixed)
        stress_scores = {seed: replay_observations(item) for seed, item in replayed.items()}
        rank = [fixed['promoted'], all(item['promoted'] for item in replayed.values()),
                min(item['min_full_gain_db'] for item in validations),
                min(item['min_ssim_gain'] for item in validations), -max(item['risk_roi'] for item in validations)]
        if cfg.get('rank_mixed_psnr'):
            rank.insert(2, min(item['mixed_psnr'] for item in (fixed_scores, *stress_scores.values())))
        if cfg.get('panel_risk_target') is not None:
            rank.insert(2, max(item['risk_roi'] for item in validations) <= cfg['panel_risk_target'])
        if cfg.get('panel_edge_risk_target') is not None:
            max_edge_risk = max(item['means'][case]['rf09']['vertical_edge']['worsened_fraction']
                                for item in validations for case in ('case0', 'case1'))
            rank.insert(2, max_edge_risk <= cfg['panel_edge_risk_target'])
        observations = {'round': name, 'sha256': pinned, 'overrides': changes, 'rank': rank,
                        'fixed': fixed_scores, 'stress': stress_scores, 'control': experiment.get('control', False)}
        print(f'RF09 finalist replay {observations}', flush=True)
        histories.append(observations)
        if not observations['control'] and (best is None or rank > best):
            best = rank
            save_checkpoint({'weights': model.state_dict(), 'epoch': epoch, 'config': config,
                             'validation': fixed, 'source_round': name, 'source_overrides': changes}, checkpoint)
    result = fit_result(checkpoint, histories, run)
    result['panel'] = histories
    return result


def fit(root, run, cfg):
    bias, rf08, rf08_threshold, development, _ = frozen_models(root, cfg['device'])
    cases = validation_data(development, bias, rf08, rf08_threshold, cfg)
    diagnostic = attribution(cases)
    save(run / 'attribution.json', diagnostic)
    print('case1 raw residual shares', diagnostic['case1']['all'], flush=True)
    if cfg.get('panel_rounds') or cfg.get('replays'):
        if not cfg.get('replays'):
            cfg = {**cfg, 'replays': [{'round': name} for name in cfg['panel_rounds']]}
        alternate = cfg.get('panel_seed')
        seeds = cfg.get('panel_seeds', []) if alternate is None else [alternate, *cfg.get('panel_seeds', [])]
        stress_cases = {seed: validation_data(development, bias, rf08, rf08_threshold,
                                             {**cfg, 'validation_seed': seed}) for seed in dict.fromkeys(seeds)}
        return replay_panel(root, run, cfg, cases, stress_cases)
    train = load_development(development, 'train')
    torch.manual_seed(cfg['seed'])
    parent = None
    if cfg.get('refine_from'):
        archive = cfg.get('refine_parent_root')
        parent_root = (root.parents[1] / archive).resolve(strict=True) if archive else root
        parent, pinned = locked_round(parent_root, cfg['refine_from'])
        if archive and cfg.get('refine_parent_pin') != pinned:
            raise ValueError('Imported refiner parent must match its declared checkpoint SHA256')
        cfg = {**cfg, 'refine_parent_config': parent['config'], 'refine_parent_sha256': pinned}
    model = make_column_model(cfg).to(cfg['device'])
    if parent:
        model.previous.load_state_dict(parent['weights'], strict=True)
    selected, last_path = (run / 'weights' / name for name in ('mean.pt', 'mean-last.pt'))
    source, gate_only = cfg.get('source_mean'), cfg.get('fit_gate_only', False)
    warm_start = cfg.get('warm_start', False)
    if source:
        saved, _ = locked_round(root, source)
        warm_coarse = cfg.get('warm_new_coarse', False)
        loaded = model.load_state_dict(saved['weights'], strict=not (gate_only or warm_coarse))
        if warm_coarse:
            expected = {key for key in model.state_dict() if key.startswith('graph.coarse.')}
            if not warm_start or not expected or set(loaded.missing_keys) != expected or loaded.unexpected_keys:
                raise ValueError('Coarse warm start must add only the absolute anchor parameters')
        if gate_only:
            expected = {key for key in model.state_dict() if key.startswith('trust.')}
            if not expected or set(loaded.missing_keys) != expected or loaded.unexpected_keys:
                raise ValueError('Trust-only fit must keep all frozen reconstruction weights')
            model.requires_grad_(False)
            model.trust.requires_grad_(True)
        elif not warm_start:
            result = validate(model.eval(), cases, cfg)
            save_checkpoint({'weights': model.state_dict(), 'epoch': saved['epoch'], 'config': cfg,
                             'validation': result}, selected)
            print(f'RF09 frozen replay {source} {result["min_full_gain_db"]:.4f} dB, risk {result["risk_roi"]:.4%}', flush=True)
            return fit_result(selected, [], run)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'])
    ema_decay = cfg.get('ema_decay', 0.)
    averaged = deepcopy(model).eval().requires_grad_(False) if ema_decay else model
    if cfg.get('cosine'):
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg['epochs'],
                                                             eta_min=cfg['learning_rate'] * .07)
    history, best = [], None
    if last_path.exists():
        recovered = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(recovered['weights'], strict=True)
        optimizer.load_state_dict(recovered['optimizer'])
        if ema_decay:
            averaged.load_state_dict(recovered['averaged'], strict=True)
        history, best = recovered['history'], recovered['best']
        if cfg.get('cosine'):
            schedule.load_state_dict(recovered['schedule'])
    for index in range(len(history), cfg['epochs']):
        rng = np.random.default_rng(cfg['seed'] + index * 31)
        model.train()
        losses = []
        for step in range(cfg['steps']):
            clean = sample_patches(train, rng, cfg['batch_size'], *cfg['patch'], cfg['device'])
            mode = ('clean', 'case0', 'case1', 'case1')[step % 4]
            if rng.random() < .5:
                clean = clean.flip((-1,))
            if cfg.get('photometric_augment'):
                if rng.random() < .5:
                    clean = clean.flip((-2,))
                if rng.random() < .25:
                    clean = 1-clean
                clean = (clean.pow(float(rng.uniform(.80, 1.20))) + float(rng.uniform(-.04, .04))).clamp(0,1)
            observed, injected = training_input(clean, mode, rng, cfg)
            with torch.no_grad():
                base = bias(observed)[0]
            consistency_weight = cfg.get('half_consistency_weight', 0.)
            consistency = 0.
            relative_loss = 0.
            if cfg.get('graph_refine'):
                candidate, _, relative_loss = model.estimate(observed, base, clean)
            elif consistency_weight:
                candidate, consistency = model.training_estimate(observed, base)
            else:
                candidate, _, _ = restore_mean(model, observed, base, gated=False)
            err = candidate - clean
            clipped = candidate.clamp(0, 1)
            level_residual = (clipped-clean) if cfg.get('clipped_level_loss') else err
            level_loss = level_residual.mean(-2).square().mean()
            pixel_loss = F.mse_loss(clipped, clean)
            dx_error = (clipped.diff(dim=-1) - clean.diff(dim=-1)).abs()
            dx_loss = dx_error.mean()
            loss = 100 * (cfg['dc_weight'] * level_loss + pixel_loss + consistency_weight*consistency)
            loss += cfg.get('graph_relative_weight', 0.)*relative_loss
            loss += cfg['dx_weight'] * dx_loss
            risk_weight = cfg.get('risk_weight', 0.)
            edge_weight = cfg.get('edge_gradient_weight', 0.)
            edge_level_weight = cfg.get('edge_level_weight', 0.)
            tail_weight = cfg.get('tail_weight', 0.)
            if risk_weight or edge_weight or edge_level_weight or tail_weight:
                reference = reference_masks(clean)
            if risk_weight or tail_weight:
                excess = (clipped - clean).abs() - (base.clamp(0, 1) - clean).abs() - 2/255
            if risk_weight:
                protected = reference['low_texture'] | reference['vertical_edge']
                penalty = excess.relu().square()
                loss += 100 * risk_weight * (penalty * protected).sum() / protected.sum().clamp_min(1)
            if tail_weight:
                soft_tail = (excess / (.45/255)).sigmoid()
                rates = [(soft_tail*reference[name]).sum()/reference[name].sum().clamp_min(1)
                         for name in ('low_texture','vertical_edge')]
                loss += tail_weight * torch.stack(rates).mean()
            if edge_weight:
                edges = reference['vertical_edge_pairs']
                loss += edge_weight * (dx_error * edges).sum() / edges.sum().clamp_min(1)
            if edge_level_weight:
                edge_pixels = reference['vertical_edge']
                n_edge = edge_pixels.sum(-2)
                supported = n_edge >= 8
                error_on_edges = (err*edge_pixels).sum(-2) / n_edge.clamp_min(1)
                loss += 100*edge_level_weight*(error_on_edges.square()*supported).sum() / supported.sum().clamp_min(1)
            if cfg.get('structure_weight'):
                loss += cfg['structure_weight'] * local_structure_error(clipped, clean)
            adc_weight = cfg.get('adc_weight', 0.)
            if adc_weight and mode != 'clean':
                forward = sensor_forward(clipped, injected)
                distance = ((observed - forward).relu() * (observed > 0)
                            + (forward - observed - 1/255).relu() * (observed < 1))
                loss += 100 * adc_weight * distance.square().mean()
            paired_weight = cfg.get('paired_weight', 0.)
            paired_dc_weight = cfg.get('paired_dc_weight', 0.)
            if (paired_weight or paired_dc_weight) and step % 4 == 2:
                alternate, _ = training_input(clean, mode, rng, cfg)
                with torch.no_grad():
                    base_alternate = bias(alternate)[0]
                replica = model(alternate, base_alternate)
                known = (observed > 0) & (observed < 1) & (alternate > 0) & (alternate < 1)
                difference = clipped-replica.clamp(0,1)
                if paired_weight:
                    loss += 100 * paired_weight * (difference.square() * known).sum() / known.sum().clamp_min(1)
                if paired_dc_weight:
                    n = known.sum(-2)
                    usable = n >= clean.shape[-2] * .20
                    discrepancy = (difference * known).sum(-2) / n.clamp_min(1)
                    loss += 100*paired_dc_weight*(discrepancy.square()*usable).sum() / usable.sum().clamp_min(1)
            if mode == 'clean':
                loss *= cfg['clean_weight']
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite RF09 training objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if ema_decay:
                with torch.no_grad():
                    for average, current in zip(averaged.parameters(), model.parameters(), strict=True):
                        average.lerp_(current, 1 - ema_decay)
            losses.append(loss.item())
        epoch = index + 1
        if cfg.get('cosine'):
            schedule.step()
        row = {'epoch': epoch, 'loss': float(np.mean(losses))}
        if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
            result = validate(averaged.eval(), cases, cfg)
            rank = [result['promoted'], result['clean_exact'], result['min_full_gain_db'],
                    result['worst_roi_db'], -result['risk_roi']]
            if best is None or rank > best:
                best = rank
                save_checkpoint({'weights': averaged.state_dict(), 'epoch': epoch, 'config': cfg, 'validation': result},
                                selected)
            row.update({key: result[key] for key in ('promoted','clean_exact','min_full_gain_db','worst_roi_db','risk_roi')})
        history.append(row)
        recovery = {'weights': model.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history, 'best': best}
        if ema_decay:
            recovery['averaged'] = averaged.state_dict()
        if cfg.get('cosine'):
            recovery['schedule'] = schedule.state_dict()
        save_checkpoint(recovery, last_path)
        print(f'column mean epoch {epoch}/{cfg["epochs"]} {row}', flush=True)
    return fit_result(selected, history, run)


def fit_result(selected, history, run):
    state = torch.load(selected, map_location='cpu', weights_only=True)
    return {'checkpoint': str(selected), 'sha256': digest(selected), 'selected_epoch': state['epoch'],
            'best': state['validation'], 'history': history,
            'source_round': state.get('source_round'), 'source_overrides': state.get('source_overrides'),
            'promotion_candidates': ['rf09'] if state['validation']['promoted'] else [],
            'attribution': str(run / 'attribution.json')}


@torch.inference_mode()
def official(root, run, cfg):
    bias, rf08, rf08_threshold, _, inputs = frozen_models(root, cfg['device'])
    directory = Path(inputs['ascnet'])
    if digest(directory / 'input_manifest.json') != inputs['official_manifest_sha256']:
        raise ValueError('Frozen official test manifest changed')
    manifest = load_input_manifest(directory)
    ascnet = author_ascnet(directory, cfg['device'])
    choice = load(run / 'decision_metrics.json')
    checkpoint = run / 'weights/mean.pt'
    if digest(checkpoint) != choice['sha256']:
        raise ValueError('Frozen RF09 checkpoint changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = make_column_model(state['config']).to(cfg['device']).eval()
    model.load_state_dict(state['weights'], strict=True)
    extra, extra_key, extra_sha256 = None, None, None
    extra_round = cfg.get('accuracy_control')
    if extra_round:
        extra_key = 'accuracy_control'
    elif cfg.get('single_control') and state['config'].get('average_members'):
        extra_round, extra_key = cfg['single_control'], 'rf09_single_locked'
    if extra_round:
        saved, extra_sha256 = locked_round(root, extra_round)
        if cfg.get('accuracy_control') and cfg['accuracy_control_sha256'] != extra_sha256:
            raise ValueError('Frozen accuracy control differs from the declared checkpoint')
        extra = make_column_model(saved['config']).to(cfg['device']).eval()
        extra.load_state_dict(saved['weights'], strict=True)
    kernel = window(cfg['device'])
    rng = np.random.RandomState(42)
    pairs = []
    for entry in manifest['pairs']:
        clean = read_image(directory / entry['clean']['path'], cfg['device'])
        archived = read_image(directory / entry['observed']['path'], cfg['device'])
        generated, degradation = generate_author_default(clean, rng)
        masks = reference_masks(clean)
        row = {'id': entry['id'], 'degradation': degradation}
        for name, observed in (('archived', archived), ('generated_script', generated), ('clean', clean)):
            base = bias(observed)[0]
            control, enabled = apply_rf08(rf08, rf08_threshold, observed, base)
            row[name] = row_stats(clean, observed, base, control, enabled, masks, model,
                                  kernel=None if name == 'clean' else kernel, ascnet=ascnet)
            if extra is not None:
                locked_one, extra_gate, _ = restore_mean(extra, observed, base)
                if not torch.equal(locked_one[~extra_gate.expand_as(base)], base[~extra_gate.expand_as(base)]):
                    raise RuntimeError('Locked extra model changed rejected pixels')
                summary = statistics(clean, locked_one, base, masks, extra_gate, None if name == 'clean' else kernel)
                summary.update(radiometric_components(locked_one, clean))
                row[name][extra_key] = summary
        pairs.append(row)
        print(f'RF09 official INFRARED {len(pairs)}/{len(manifest["pairs"])}', flush=True)
    return {'per_image': pairs, 'means': {name: summarize_mean([item[name] for item in pairs])
                                           for name in ('archived', 'generated_script', 'clean')},
            'sha256': choice['sha256'], 'frozen_inputs': inputs,
            'single_sha256': extra_sha256 if extra_key == 'rf09_single_locked' else None,
            'accuracy_control_sha256': extra_sha256 if extra_key == 'accuracy_control' else None,
            'promoted_on_validation': bool(choice['promotion_candidates'])}


def finish_mean(root, rounds, spent, reason, selection):
    report = load(root / 'rounds' / selection / 'official_results.json') if selection else {}
    summary = {'state': 'complete', 'rounds': rounds, 'gpu_budget_used_conservative_seconds': spent,
               'stop_reason': reason, 'official_round': selection, 'official_comparison': report.get('means', {})}
    save(root / 'phase_summary.json', summary)
    save(root / 'phase_status.json', summary)
    save(root / 'status.json', {**summary, 'run_dir': str(root), 'summary': str(root / 'phase_summary.json')})
    print(f'{root.name} completed after {len(rounds)} rounds. {reason}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('fit', 'test'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root, run = args.root.resolve(strict=True), args.run.resolve(strict=True)
    if args.output:
        func = fit if args.operation == 'fit' else official
        save(args.output, func(root, run, load(run / 'config.json')))
    else:
        stage, filename = ('training','decision_metrics.json') if args.operation == 'fit' else ('test','official_results.json')
        rows = launch_job(root, run, stage, 'column-mean', ['-m', 'passive_thermal.column_mean_study',
                                                          args.operation, root, '--run', run])
        save(run / filename, rows)


if __name__ == '__main__':
    main()
