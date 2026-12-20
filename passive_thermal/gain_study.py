"""Run the matched RF08 gain-fallback study through the existing watchdog."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .column_correction import ColumnCorrector, digest, load_development, perturb, sample_patches, window
from .column_cycle import launch_job
from .gain_eval import REGIONS, reference_masks, score_restoration
from .gain_gate import GainGate, fallback
from .public_destripe import author_ascnet, generate_author_default, load_input_manifest, read_image, scores
from .run import save_checkpoint
from .study import load, save


def frozen_bias(root, device):
    inputs = load(root / 'phase_inputs.json')
    reference = Path(inputs['development'])
    checkpoint = Path(inputs['bias_checkpoint'])
    if digest(reference / 'data.json') != inputs['development_sha256'] or digest(checkpoint) != inputs['bias_sha256']:
        raise ValueError('Frozen development manifest or RF07 checkpoint changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = saved['config']
    model = ColumnCorrector('bias', cfg['width'], cfg['evidence'], cfg['parameterization'])
    model.load_state_dict(saved['weights'], strict=True)
    return model.to(device).eval().requires_grad_(False), reference, inputs


def statistics(clean, restored, bias, masks, enabled, kernel=None):
    restored, bias = restored.clamp(0, 1), bias.clamp(0, 1)
    by_region = score_restoration(clean, restored, bias, masks, worsening_tolerance_dn=2)
    row = {name: {key: value.item() for key, value in group.items()} for name, group in by_region.items()}
    row['active_columns'] = int(enabled.sum().item())
    row['columns'] = enabled.numel()
    for name in REGIONS:
        row[name]['active_pixels'] = int((enabled & masks[name]).sum().item())
    if kernel is not None:
        row['author_scores'] = scores(restored, clean, kernel)
    return row


def pool(rows):
    summary = {}
    for region in REGIONS:
        base = rows[0][region]
        total = {key: sum(row[region][key] for row in rows) for key in base}
        n = total['pixels']
        if not n:
            summary[region] = {'pixels': 0}
            continue
        mse = total['squared_error_sum'] / n
        horizontal_pairs = total['edge_horizontal_pairs']
        summary[region] = {
            'pixels': n,
            'psnr_pooled': -10 * math.log10(mse) if mse else None,
            'mae_dn': total['absolute_error_sum'] / n * 255,
            'worsened_fraction': total['worsened_pixels'] / n,
            'active_fraction': total['active_pixels'] / n,
            'horizontal_pairs': horizontal_pairs,
            'horizontal_mae_dn': total['edge_horizontal_absolute_error_sum'] / horizontal_pairs * 255
            if horizontal_pairs else None,
        }
    summary['coverage'] = sum(row['active_columns'] for row in rows) / sum(row['columns'] for row in rows)
    if 'author_scores' in rows[0]:
        summary['author_scores'] = {key: float(np.mean([row['author_scores'][key] for row in rows]))
                                    for key in ('psnr', 'ssim', 'mse')}
    return summary


@torch.inference_mode()
def cache_validation(reference, model, cfg):
    clean = load_development(reference, 'validation', cfg['device'])
    by_case = {'clean': clean}
    for index, condition in enumerate(('case0', 'case1')):
        by_case[condition] = perturb(clean, condition, np.random.default_rng(cfg['validation_seed'] + index))[0]
    return {name: [(x, y, model(y)[0], reference_masks(x)) for x, y in zip(clean.split(1), corrupted.split(1), strict=True)]
            for name, corrupted in by_case.items()}


def matched_rows(clean, observed, base, masks, model, thresholds, *, kernel=None, ascnet=None):
    prediction = model(observed, base)
    candidate = prediction[0]
    disabled = torch.zeros_like(base[:, :, :1, :], dtype=torch.bool)
    rows = {
        'bias': statistics(clean, base, base, masks, disabled, kernel),
        'ungated': statistics(clean, candidate, base, masks, ~disabled, kernel),
    }
    geometry, _ = model.masks(observed, base, prediction, 0.)
    for threshold in thresholds:
        enabled = geometry & (prediction[2].sigmoid()[:, None, None, :] >= threshold)
        restored = fallback(base, candidate, enabled)
        rejected = ~enabled.expand_as(base)
        if not torch.equal(restored[rejected], base[rejected]):
            raise RuntimeError('Fallback changed a rejected pixel')
        rows[str(threshold)] = statistics(clean, restored, base, masks, enabled, kernel)
    if ascnet is not None:
        rows['ascnet'] = statistics(clean, ascnet(observed), base, masks, disabled, kernel)
    return rows


def summarize(rows):
    return {name: pool([row[name] for row in rows]) for name in rows[0]}


def improvement(candidate, bias, region='full'):
    return candidate[region]['psnr_pooled'] - bias[region]['psnr_pooled']


@torch.inference_mode()
def validate(model, cache, cfg):
    thresholds = cfg['thresholds']
    cases = {name: summarize([matched_rows(*row, model, thresholds) for row in rows])
             for name, rows in cache.items()}
    candidates = []
    cap = cfg['promotion']
    for threshold in thresholds:
        key = str(threshold)
        current = {case: stage[key] for case, stage in cases.items()}
        bias = {case: stage['bias'] for case, stage in cases.items()}
        mixed_gain = improvement(current['case1'], bias['case1'])
        regions = ('low_texture', 'vertical_edge')
        worst_region_gain = min(improvement(current[case], bias[case], region)
                                for case in current for region in regions)
        worst_region_worsening = max(current[case][region]['worsened_fraction']
                                     for case in current for region in regions)
        gain_coverage = current['case1']['coverage']
        clean_mae = current['clean']['full']['mae_dn']
        clean_added = clean_mae - bias['clean']['full']['mae_dn']
        additive_gain = improvement(current['case0'], bias['case0'])
        safe = (clean_added <= cap['clean_added_mae_dn'] and additive_gain >= -cap['max_case0_loss_db']
                and worst_region_gain >= -cap['max_roi_loss_db'] and worst_region_worsening <= cap['max_roi_worsened'])
        candidates.append({'threshold': threshold, 'case1_gain_db': mixed_gain, 'case0_gain_db': additive_gain,
                           'worst_roi_gain_db': worst_region_gain, 'worst_roi_worsened_fraction': worst_region_worsening,
                           'clean_mae_dn': clean_mae, 'clean_added_mae_dn': clean_added, 'coverage': gain_coverage,
                           'safe': safe, 'eligible': safe and gain_coverage >= cap['coverage']})
    ranked = sorted(candidates, key=lambda x: (x['eligible'], x['safe'], x['case1_gain_db'], -x['coverage']), reverse=True)
    chosen = ranked[0]
    promoted = chosen['eligible'] and chosen['case1_gain_db'] >= cap['min_case1_gain_db']
    return {'cases': cases, 'thresholds': candidates, 'chosen': chosen, 'promoted': promoted}


def target_gain(cfg, clean, base, physical_gain):
    if cfg['target'] == 'physical':
        return physical_gain
    centered_base = base - base.mean(-2, keepdim=True)
    centered_clean = clean - clean.mean(-2, keepdim=True)
    energy = centered_base.square().sum(-2)
    cross = (centered_base * centered_clean).sum(-2)
    scale = (cross / energy.clamp_min(1e-6)).clamp(.8, 1.25)
    return torch.where(energy >= clean.shape[-2] * (.018 ** 2), scale.reciprocal() - 1, 0.)[:, 0]


@torch.inference_mode()
def decomposition_oracle(cache):
    """Measure the remaining MSE with one optimal DC or contrast update per column."""
    diagnostics = {}
    for condition, rows in cache.items():
        sums = {'bias': 0., 'contrast_oracle': 0., 'column_mean_oracle': 0., 'column_affine_oracle': 0.}
        pixels = 0
        for clean, _, base, _ in rows:
            clean, base = clean.double(), base.double()
            center = base.mean(-2, keepdim=True)
            clean_center = clean.mean(-2, keepdim=True)
            contrast = base - center
            scale = (contrast * (clean - clean_center)).sum(-2, keepdim=True)
            scale /= contrast.square().sum(-2, keepdim=True).clamp_min(1e-12)
            scale = scale.clamp(.8, 1.25)
            predictions = {'bias': base, 'contrast_oracle': center + contrast * scale,
                           'column_mean_oracle': clean_center + contrast,
                           'column_affine_oracle': clean_center + contrast * scale}
            for name, prediction in predictions.items():
                sums[name] += (prediction.clamp(0, 1) - clean).square().sum().item()
            pixels += clean.numel()
        diagnostics[condition] = {name: -10 * math.log10(err / pixels) for name, err in sums.items()}
    return diagnostics


def train(root, run, cfg):
    device = cfg['device']
    torch.manual_seed(cfg['seed'])
    bias, reference, _ = frozen_bias(root, device)
    images = load_development(reference, 'train')
    cache = cache_validation(reference, bias, cfg)
    model = GainGate(cfg).to(device)
    checkpoint, last_path = (run / 'weights' / name for name in ('gain.pt', 'gain-last.pt'))
    source = cfg.get('source_gain')
    if source or cfg.get('analytic'):
        if source:
            predecessor = root / 'rounds' / source
            previous = predecessor / 'weights/gain.pt'
            locked = load(predecessor / 'decision_metrics.json')
            if digest(previous) != locked['sha256']:
                raise ValueError('Frozen gain source checkpoint changed')
            model.load_state_dict(torch.load(previous, map_location='cpu', weights_only=True)['weights'], strict=True)
        result = validate(model.eval(), cache, cfg)
        save_checkpoint({'weights': model.state_dict(), 'epoch': 0, 'config': cfg, 'validation': result}, checkpoint)
        print(f'analytic validation {result["chosen"]}', flush=True)
        return selected_result(checkpoint, [], cache)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    history, best = [], None
    if last_path.exists():
        last = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(last['weights'], strict=True)
        optimizer.load_state_dict(last['optimizer'])
        history, best = last['history'], last['best']
    for index in range(len(history), cfg['epochs']):
        rng = np.random.default_rng(cfg['seed'] + index * 19)
        model.train()
        losses = []
        for step in range(cfg['steps']):
            clean = sample_patches(images, rng, cfg['batch_size'], *cfg['patch'], device)
            name = ('clean', 'case0', 'case1', 'case1')[step % 4]
            if name == 'clean':
                observed, physical_gain = clean, torch.zeros_like(clean[:, 0, 0])
            else:
                observed, _, physical_gain = perturb(clean, name, rng)
            with torch.no_grad():
                base = bias(observed)[0]
                target = target_gain(cfg, clean, base, physical_gain)
            candidate, gain, confidence, _, _ = model(observed, base)
            change = ((base.clamp(0, 1) - clean).square() - (candidate.clamp(0, 1) - clean).square()).mean(-2)[:, 0]
            benefit = (change.detach() > 1e-7).to(confidence.dtype)
            confidence_loss = F.binary_cross_entropy_with_logits(confidence, benefit, reduction='none')
            confidence_loss *= 1 + (cfg.get('positive_weight', 1.) - 1) * benefit
            loss = (F.l1_loss(candidate.clamp(0, 1), clean) + cfg['gain_weight'] * F.smooth_l1_loss(gain, target, beta=.02)
                    + .01 * confidence_loss.mean())
            if name == 'clean':
                loss *= 2
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite RF08 loss at epoch {index + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        epoch = index + 1
        record = {'epoch': epoch, 'loss': float(np.mean(losses))}
        if epoch % cfg['validate_every'] == 0 or epoch == cfg['epochs']:
            model.eval()
            result = validate(model, cache, cfg)
            winner = result['chosen']
            rank = [result['promoted'], winner['eligible'], winner['safe'], winner['case1_gain_db']]
            if best is None or rank > best:
                best = rank
                save_checkpoint({'weights': model.state_dict(), 'epoch': epoch, 'config': cfg,
                                 'validation': result}, checkpoint)
            record['gate'] = winner
        history.append(record)
        save_checkpoint({'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'history': history, 'best': best}, last_path)
        print(f'gain epoch {epoch}/{cfg["epochs"]} {record}', flush=True)
    return selected_result(checkpoint, history, cache)


def selected_result(checkpoint, history, cache):
    selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
    result = selected['validation']
    return {'selected_epoch': selected['epoch'], 'checkpoint': str(checkpoint), 'sha256': digest(checkpoint),
            'best': result, 'history': history, 'validation_oracles_pooled_psnr': decomposition_oracle(cache),
            'promotion_candidates': ['gain_fallback'] if result['promoted'] else []}


@torch.inference_mode()
def test(root, run, cfg):
    device = cfg['device']
    bias, _, inputs = frozen_bias(root, device)
    reference = Path(inputs['ascnet'])
    if digest(reference / 'input_manifest.json') != inputs['official_manifest_sha256']:
        raise ValueError('Frozen official manifest changed')
    manifest = load_input_manifest(reference)
    locked = load(run / 'decision_metrics.json')
    checkpoint = run / 'weights' / 'gain.pt'
    if digest(checkpoint) != locked['sha256']:
        raise ValueError('Selected gain weights changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = GainGate(saved['config']).to(device).eval()
    model.load_state_dict(saved['weights'], strict=True)
    threshold = locked['best']['chosen']['threshold']
    ascnet, kernel = author_ascnet(reference, device), window(device)
    rng = np.random.RandomState(42)
    pairs = []
    for entry in manifest['pairs']:
        clean = read_image(reference / entry['clean']['path'], device)
        corrupted = read_image(reference / entry['observed']['path'], device)
        generated, degradation = generate_author_default(clean, rng)
        masks = reference_masks(clean)
        item = {'id': entry['id'], 'degradation': degradation}
        for name, observed in (('archived', corrupted), ('generated_script', generated), ('clean', clean)):
            methods = matched_rows(clean, observed, bias(observed)[0], masks, model, [threshold],
                                   kernel=None if name == 'clean' else kernel, ascnet=ascnet)
            methods['gain_fallback'] = methods.pop(str(threshold))
            if not locked['promotion_candidates']:
                methods['gain_diagnostic'] = methods['gain_fallback']
                methods['gain_fallback'] = methods['bias']
            item[name] = methods
        pairs.append(item)
        print(f'official paired {len(pairs)}/{len(manifest["pairs"])}', flush=True)
    return {'per_image': pairs, 'means': {case: summarize([row[case] for row in pairs])
                                           for case in ('archived', 'generated_script', 'clean')},
            'checkpoint_sha256': locked['sha256'], 'bias_sha256': inputs['bias_sha256'], 'threshold': threshold,
            'promotion_passed': bool(locked['promotion_candidates']), 'official_manifest_sha256': inputs['official_manifest_sha256']}


def finish_gain(root, rounds, spent, reason, selection):
    comparison = load(root / 'rounds' / selection / 'official_results.json') if selection else {}
    summary = {'state': 'complete', 'rounds': rounds, 'gpu_budget_used_conservative_seconds': spent,
               'stop_reason': reason, 'official_round': selection, 'promotion_passed': comparison.get('promotion_passed'),
               'official_comparison': comparison.get('means', {})}
    save(root / 'phase_summary.json', summary)
    save(root / 'phase_status.json', summary)
    save(root / 'status.json', {**summary, 'run_dir': str(root), 'summary': str(root / 'phase_summary.json')})
    print(f'Phase complete after {len(rounds)} rounds. {reason}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('fit', 'test'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root, run = args.root.resolve(strict=True), args.run.resolve(strict=True)
    if args.output:
        cfg = load(run / 'config.json')
        save(args.output, (train if args.operation == 'fit' else test)(root, run, cfg))
        return
    phase = 'training' if args.operation == 'fit' else 'test'
    filename = 'decision_metrics.json' if args.operation == 'fit' else 'official_results.json'
    value = launch_job(root, run, phase, 'gain', ['-m', 'passive_thermal.gain_study', args.operation,
                                                  root, '--run', run])
    save(run / filename, value)


if __name__ == '__main__':
    main()
