"""Command-line entry points for civilian passive thermal scene parsing and NUC."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import torch

from .data import Manifest, known_offsets
from .engine import SceneModel, observe, training_loss
from .metrics import SegmentationMetrics, correction_metrics


def batch(item, device):
    result = {key: value.unsqueeze(0).to(device) if isinstance(value, torch.Tensor) else value
              for key, value in item.items()}
    result['supported'] = torch.tensor([item['supported']], device=device)
    return result


def json_result(value, path):
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(path)
    print(content, end='')


def export_item(directory, index, payload):
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in payload.items()}, directory / f'{index:06d}.pt')


def progress(every, step, count, stage, details=''):
    if every and (step == 1 or step % every == 0 or step == count):
        print(f'{stage} [{step}/{count}] {details}'.rstrip(), file=sys.stderr, flush=True)


def save_checkpoint(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate_seg(model, manifest, split, center, device, exports=None, progress_every=0, selection=False):
    model.eval()
    dataset = manifest.dataset(split, 'seg')
    groups = defaultdict(lambda: SegmentationMetrics(manifest.classes))
    for index, item in enumerate(dataset):
        sample = batch(item, device)
        obs = observe(sample, center)
        output = model(sample, obs)
        metrics = SegmentationMetrics(manifest.classes)
        metrics.add(output, sample['label'], manifest.ignore_index, item['supported'], selection)
        labels = ('all',) if selection else ('all', f'bound:{item["kind"]}', f'stratum:{item["stratum"]}',
                                             f'session:{item["session"]}', f'condition:{item["condition"]}',
                                             f'condition:{item["condition"]}/stratum:{item["stratum"]}')
        for group in labels:
            groups[group].merge(metrics)
        export_item(exports, index, {'id': item['id'], 'kind': item['kind'],
                                    **{key: output[key] for key in ('label', 'stable', 'margin')}})
        progress(progress_every, index + 1, len(dataset), split)
    return {key: group.result(manifest.report_without_background) for key, group in groups.items()}


def train(args, manifest):
    if (args.epochs < 1 or not math.isfinite(args.margin_weight) or args.margin_weight < 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        raise ValueError('Invalid epoch, margin or learning-rate configuration')
    torch.manual_seed(args.seed)
    dataset = manifest.dataset('train', 'seg')
    manifest.dataset('val', 'seg')
    model = SceneModel(manifest.classes, args.variant).to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = -math.inf
    log = []
    if args.resume_state and args.resume_state.exists():
        resume = torch.load(args.resume_state, map_location='cpu', weights_only=True)
        model.load_state_dict(resume['weights'])
        optim.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['rng'])
        best, log = resume['best'], resume['log']
        print(f'Resuming training after epoch {len(log)}', file=sys.stderr, flush=True)
    for epoch in range(len(log), args.epochs):
        model.train()
        losses = []
        for step, index in enumerate(torch.randperm(len(dataset)).tolist(), 1):
            sample = batch(dataset[index], args.device)
            if args.nominal_training:
                sample['image'] = sample.get('clean', sample['image'])
            if args.variant == 'augment' and (not args.respect_manifest_strength or 'strength' in sample):
                height, width = sample['image'].shape[-2:]
                strength = sample.get('strength') if args.respect_manifest_strength else (0.02, 0.04, 0.06)[(epoch + index) % 3]
                (rows, columns), _ = known_offsets(height, width, strength, f'augmentation:{args.seed}:{epoch}:{sample["id"]}')
                source = sample.get('clean', sample['image'])
                sample['image'] = source + rows.to(args.device)[None, None, :, None] + columns.to(args.device)[None, None, None, :]
            obs = observe(sample, args.center)
            output = model(sample, obs)
            loss = training_loss(output, obs, sample['label'], manifest.ignore_index, args.margin_weight)
            if loss is None:
                continue
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f'Non-finite loss at epoch {epoch + 1}, sample {sample["id"]}')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(value)
            progress(args.progress_every, step, len(dataset), f'train epoch {epoch + 1}/{args.epochs}',
                     f'device={args.device} loss={value:.6g}')
        validation = evaluate_seg(model, manifest, 'val', args.center, args.device,
                                  progress_every=args.progress_every, selection=True)
        score = validation['all']['miou']
        if not losses or score is None:
            raise ValueError('Train and validation both need evaluated labels')
        log.append({'epoch': epoch + 1, 'loss': sum(losses) / len(losses), 'val_miou': score})
        progress(args.progress_every, 1, 1, f'epoch {epoch + 1}/{args.epochs}', f'val_miou={score:.6g}')
        if score > best:
            best = score
            state = {'weights': model.state_dict(), 'variant': args.variant, 'classes': manifest.classes,
                     'center': args.center, 'selected_split': 'val', 'epoch': epoch + 1, 'seed': args.seed}
            save_checkpoint(state, args.checkpoint)
        if args.resume_state:
            save_checkpoint({'weights': model.state_dict(), 'optimizer': optim.state_dict(),
                             'rng': torch.get_rng_state(), 'best': best, 'log': log}, args.resume_state)
    return {'epochs': log, 'best_val_miou': best}


def evaluate_nuc(args, manifest):
    rows = []
    dataset = manifest.dataset(args.split, 'nuc')
    with torch.no_grad():
        for index, item in enumerate(dataset):
            sample = batch(item, args.device)
            obs = observe(sample, args.center)
            rows.append({'id': item['id'], 'kind': item['kind'], 'session': item['session'],
                         'stratum': item['stratum'], 'condition': item['condition'], **correction_metrics(sample, obs)})
            bounds = {key: obs[key] for key in ('restored', 'calibrated', 'lower', 'upper', 'row_radius', 'column_radius', 'supported')}
            export_item(args.exports, index, {'id': item['id'], 'kind': item['kind'], **bounds})
            progress(args.progress_every, index + 1, len(dataset), f'nuc {args.center}')
    groups = defaultdict(list)
    for row in rows:
        for label in ('all', f'bound:{row["kind"]}', f'stratum:{row["stratum"]}', f'session:{row["session"]}',
                      f'condition:{row["condition"]}'):
            groups[label].append(row)
    summary = {}
    for label, members in groups.items():
        means = {'samples': len(members), 'paired_samples': sum('mse' in row for row in members)}
        for key in ('psnr', 'ssim', 'roughness', 'row_profile_rms', 'column_profile_rms', 'row_gradient_error',
                    'column_gradient_error', 'input_strong_row_gradient_change', 'input_strong_column_gradient_change',
                    'reference_in_joint_box'):
            values = [row[key] for row in members if row.get(key) is not None]
            means[key] = sum(values) / len(values) if values else None
        summary[label] = means
    return {'split': args.split, 'center': args.center, 'summary': summary, 'samples': rows}


def measure_bounds(args):
    design = json.loads(args.input.read_text(encoding='utf-8'))
    if not 0 < args.alpha < 1 or not all(design.get(key) for key in ('sensor', 'session', 'full_scale', 'reference_id')):
        raise ValueError('Explicit sensor, operating session, fixed scale, reference and 0 < alpha < 1 required')
    session_scores = defaultdict(float)
    for entry in design['residuals']:
        score = 0.0
        for axis in ('row', 'column'):
            center = torch.tensor(design[f'{axis}_center'], dtype=torch.float64)
            scale = torch.tensor(design[f'{axis}_scale'], dtype=torch.float64)
            residual = torch.tensor(entry[axis], dtype=torch.float64)
            if (center.ndim != 1 or center.shape != scale.shape or residual.shape != scale.shape
                    or not torch.isfinite(center).all() or not torch.isfinite(scale).all() or not torch.isfinite(residual).all()
                    or (scale <= 0).any() or abs(center.sum().item()) > 1e-10 or abs(residual.sum().item()) > 1e-10):
                raise ValueError(f'Invalid zero-mean residual or scale for {axis}')
            score = max(score, (residual.abs() / scale).max().item())
        session = entry['session']
        if not session or session == design['session']:
            raise ValueError('Calibration residuals require independent fitting sessions')
        session_scores[session] = max(score, session_scores[session])
    rank = math.ceil((1 - args.alpha) * (len(session_scores) + 1))
    if rank > len(session_scores):
        raise ValueError('Too few calibration sessions for the requested finite simultaneous bound')
    radius_factor = sorted(session_scores.values())[rank - 1]
    output = {key: design[key] for key in ('sensor', 'session', 'full_scale', 'reference_id', 'row_center', 'column_center')}
    output.update(model='centered_additive', coordinate_system='native', alpha=args.alpha,
                  fitting_sessions=len(session_scores), radius_factor=radius_factor)
    for axis in ('row', 'column'):
        output[f'{axis}_radius'] = [radius_factor * value for value in design[f'{axis}_scale']]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('train-seg', 'eval-seg', 'nuc'):
        command = sub.add_parser(name)
        command.add_argument('manifest', type=Path)
        command.add_argument('--device', default='cpu')
        command.add_argument('--output', type=Path)
        command.add_argument('--progress-every', type=int, default=0)
        if name in ('train-seg', 'eval-seg'):
            command.add_argument('--checkpoint', type=Path, required=True)
        if name != 'train-seg':
            command.add_argument('--split', choices=('val', 'test'), required=True)
            command.add_argument('--exports', type=Path)
        if name != 'eval-seg':
            command.add_argument('--center', choices=('zero', 'calibrated', 'projected', 'highpass'), default='calibrated')
        if name == 'train-seg':
            command.add_argument('--variant', choices=('axial', 'raw', 'augment', 'project', 'restore'), default='axial')
            command.add_argument('--epochs', type=int, default=1)
            command.add_argument('--seed', type=int, default=42)
            command.add_argument('--learning-rate', type=float, default=1e-3)
            command.add_argument('--margin-weight', type=float, default=0.2)
            command.add_argument('--nominal-training', action='store_true')
            command.add_argument('--respect-manifest-strength', action='store_true')
            command.add_argument('--resume-state', type=Path)
    calibration = sub.add_parser('calibrate')
    calibration.add_argument('input', type=Path)
    calibration.add_argument('--alpha', type=float, required=True)
    calibration.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'calibrate':
        result = measure_bounds(args)
    else:
        manifest = Manifest(args.manifest)
        if args.command == 'train-seg':
            result = train(args, manifest)
        elif args.command == 'nuc':
            result = evaluate_nuc(args, manifest)
        else:
            state = torch.load(args.checkpoint, weights_only=True, map_location=args.device)
            if state['selected_split'] != 'val' or state['classes'] != manifest.classes:
                raise ValueError('Checkpoint does not match the task or validation-only selection')
            model = SceneModel(manifest.classes, state['variant']).to(args.device)
            model.load_state_dict(state['weights'])
            result = evaluate_seg(model, manifest, args.split, state['center'], args.device, args.exports,
                                  args.progress_every)
    json_result(result, args.output)


if __name__ == '__main__':
    main()
