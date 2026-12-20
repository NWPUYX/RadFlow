"""Controlled SegFormer-B0 comparison using the frozen RF02 manifests."""

import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Manifest, known_offsets
from .engine import observe, training_loss
from .metrics import SegmentationMetrics, boundaries, fraction
from .run import progress, save_checkpoint
from .segformer import ThermalSegFormer
from .study import SEGMENTATION, load, run_job, save


VARIANTS = {'raw': ('raw', 0.0), 'augment': ('augment', 0.0),
            'axial-no-margin': ('axial', 0.0), 'axial': ('axial', 0.2)}
MECHANISM_CONTROLS = {'project': ('project', 0.0), 'restore': ('restore', 0.0)}
BINS = 2048
TARGETS = (0.25, 0.50, 0.75, 0.90, 0.95, 1.0)


def identity(items):
    return items


def loader(manifest, split, batch_size, seed=None):
    return DataLoader(manifest.dataset(split, 'seg'), batch_size=batch_size,
                      shuffle=seed is not None, generator=None if seed is None else torch.Generator().manual_seed(seed),
                      collate_fn=identity)


def tensors(items, device, variant=None, seed=None, epoch=None):
    images = []
    for item in items:
        image = item['image']
        if variant is not None and 'clean' in item:
            image = item['clean']
            if variant != 'raw':
                rows, cols = known_offsets(*image.shape[-2:], item['strength'],
                                          f'RF03:train:{seed}:{epoch}:{item["id"]}')[0]
                image = image + rows[None, :, None] + cols[None, None, :]
        images.append(image)
    sample = {'image': torch.stack(images).to(device),
              'supported': torch.tensor([item['supported'] for item in items], device=device)}
    for name in ('label', 'row_center', 'column_center', 'row_radius', 'column_radius'):
        sample[name] = torch.stack([item[name] for item in items]).to(device)
    return sample


def model_output(model, sample, *, training, certify=True):
    observation = observe(sample, 'highpass' if model.variant == 'restore' else 'calibrated')
    if model.variant in ('axial', 'project'):
        source = observation['invariant']
    elif model.variant == 'restore':
        source = observation['restored']
    else:
        source = sample['image']
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=source.is_cuda):
        params = model.coefficients(source)
    if training:
        observation['radius'] = observation['radius'].float()
    else:
        params = params.double()
    return model.predictions(params, observation, certifying=not training and certify), observation


def coverage_counts(output, target, ignore, supported, class_count=None):
    target = target[0].cpu()
    prediction = output['label'][0, 0].cpu()
    valid = target != ignore
    truth_edges, predicted_edges = boundaries(target, valid), boundaries(prediction, valid)
    if output['slopes'] is not None and supported:
        score = output['margin'][0, 0].cpu()
    else:
        top = output['logits'][0].topk(2, dim=0).values.cpu()
        score = top[0] - top[1]
    if not torch.isfinite(score[valid]).all():
        raise ValueError('Non-finite score on an evaluated pixel')
    indices = ((score[valid].atan() / math.pi + 0.5) * BINS).long().clamp_(0, BINS - 1).numpy()
    counts = []
    for mask in (valid, prediction != target, predicted_edges, predicted_edges & truth_edges):
        counts.append(np.bincount(indices[mask[valid].numpy()], minlength=BINS))
    result = np.stack(counts), int(truth_edges.sum())
    if class_count is None:
        return result
    classes = target[valid].numpy()
    class_hist = np.bincount(BINS * classes + indices, minlength=class_count * BINS).reshape(class_count, BINS)
    return (*result, class_hist)


def matched_coverage(hist, truth_edges):
    hist = hist[:, ::-1]
    total = hist[0].sum()
    cumulative = hist.cumsum(axis=1)
    rows = []
    for target in TARGETS:
        selected = target * total
        if not selected:
            rows.append({'coverage': target, 'risk': None, 'boundary_f1': None})
            continue
        index = np.searchsorted(cumulative[0], selected)
        previous = cumulative[:, index - 1] if index else np.zeros(4)
        weight = (selected - previous[0]) / hist[0, index]
        _, errors, edges, intersection = previous + weight * hist[:, index]
        rows.append({'coverage': target, 'risk': fraction(float(errors), float(selected)),
                     'boundary_f1': fraction(float(2 * intersection), float(edges + truth_edges))})
    return rows


@torch.no_grad()
def evaluate(model, manifest, split, config):
    model.eval()
    validation = split == 'val'
    groups = defaultdict(lambda: SegmentationMetrics(manifest.classes))
    bins = defaultdict(lambda: np.zeros((4, BINS), dtype=np.int64))
    edge_counts = defaultdict(int)
    batches = loader(manifest, split, config['batch_size'])
    for index, items in enumerate(batches, 1):
        sample = tensors(items, config['device'])
        output, _ = model_output(model, sample, training=False, certify=not validation)
        for i, item in enumerate(items):
            result = {key: value[i:i + 1] if value is not None else None for key, value in output.items()}
            target = sample['label'][i:i + 1]
            if validation:
                groups['all'].add(result, target, manifest.ignore_index, item['supported'], selection=True)
                continue
            image_metrics = SegmentationMetrics(manifest.classes)
            image_metrics.add(result, target, manifest.ignore_index, item['supported'])
            hist, edges = coverage_counts(result, target, manifest.ignore_index, item['supported'])
            condition, stratum = item['condition'], item['stratum']
            for group in ('all', f'condition:{condition}', f'condition:{condition}/stratum:{stratum}'):
                groups[group].merge(image_metrics)
                bins[group] += hist
                edge_counts[group] += edges
        progress(50, index, len(batches), split)
    output = {group: metrics.result(manifest.report_without_background) for group, metrics in groups.items()}
    if not validation:
        for group, result in output.items():
            result['matched_coverage'] = matched_coverage(bins[group], edge_counts[group])
    return output


def fit(run, args, config, manifest):
    torch.manual_seed(config['seed'])
    variant, margin_weight = (VARIANTS | MECHANISM_CONTROLS)[args.variant]
    model = ThermalSegFormer(manifest.classes, variant)
    model.load_imagenet_encoder(run / 'initial' / 'mit-b0.pth')
    model.to(config['device'])
    encoder = list(model.stages.parameters())
    decoder = [*model.projections.parameters(), *model.fuse.parameters(), *model.head.parameters()]
    rates = (config['encoder_lr'], config['decoder_lr'])
    optim = torch.optim.AdamW([{'params': encoder, 'lr': rates[0]}, {'params': decoder, 'lr': rates[1]}],
                             weight_decay=config['weight_decay'])
    key = f'{args.dataset}-{args.variant}'
    if args.seed is not None:
        key += f'-s{args.seed}'
    checkpoint = run / 'weights' / f'{key}.pt'
    recovery = run / 'weights' / 'recovery' / f'{key}.pt'
    log, best = [], -math.inf
    if recovery.exists():
        state = torch.load(recovery, map_location='cpu', weights_only=True)
        model.load_state_dict(state['weights'])
        optim.load_state_dict(state['optim'])
        log, best = state['history'], state['best']
    epochs = config['epochs']
    for epoch in range(len(log), epochs):
        started = time.perf_counter()
        model.train()
        seed = config['seed'] + 10000 * epoch
        torch.manual_seed(seed)
        batches = loader(manifest, 'train', config['batch_size'], seed)
        max_steps = epochs * len(batches)
        warmup = min(300, max_steps // 5)
        losses = []
        for index, items in enumerate(batches, 1):
            step = epoch * len(batches) + index
            factor = step / warmup if step < warmup else max(0.01, (1 - step / max_steps) ** 0.9)
            for group, rate in zip(optim.param_groups, rates, strict=True):
                group['lr'] = rate * factor
            sample = tensors(items, config['device'], variant=variant, seed=config['seed'], epoch=epoch)
            optim.zero_grad(set_to_none=True)
            output, obs = model_output(model, sample, training=True)
            loss = training_loss(output, obs, sample['label'], manifest.ignore_index, margin_weight)
            if loss is None:
                continue
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f'Non-finite loss at {key} epoch {epoch + 1} batch {index}')
            loss.backward()
            optim.step()
            losses.append(value)
            progress(10, index, len(batches), f'{key} train {epoch + 1}/{epochs}',
                     f'device={config["device"]} loss={value:.5f}')
        score = evaluate(model, manifest, 'val', config)['all']['miou']
        if score is None or not losses:
            raise ValueError('Empty validation score or training losses')
        log.append({'epoch': epoch + 1, 'val_miou': score, 'mean_loss': sum(losses) / len(losses),
                    'seconds': time.perf_counter() - started})
        print(log[-1], flush=True)
        metadata = {'variant': variant, 'key': key, 'classes': manifest.classes, 'seed': config['seed'],
                    'selected_split': 'val', 'epoch': epoch + 1}
        if score > best:
            best = score
            save_checkpoint({'weights': model.state_dict(), **metadata}, checkpoint)
        save_checkpoint({'weights': model.state_dict(), 'optim': optim.state_dict(),
                         'history': log, 'best': best, **metadata}, recovery)
    with checkpoint.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    return {'key': key, 'best_val_miou': best, 'selected_epoch': max(log, key=lambda row: row['val_miou'])['epoch'],
            'history': log, 'checkpoint': str(checkpoint), 'sha256': digest}


def check(run, config):
    torch.manual_seed(config['seed'])
    device = config['device']
    checkpoint = run / 'initial' / 'mit-b0.pth'
    with checkpoint.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if digest != load(run / 'initial' / 'provenance.json')['sha256']:
        raise ValueError('Unexpected encoder file contents')
    model = ThermalSegFormer(9, 'axial').to(device)
    copied = model.load_imagenet_encoder(checkpoint)
    axis = known_offsets(96, 128, 0.04, 'rf03-gate')
    rows, columns = axis[0]
    clean = torch.rand((1, 1, 96, 128), dtype=torch.float64, device=device)
    item = {'image': clean, 'supported': torch.tensor([True], device=device),
            'row_center': torch.zeros((1, 96), device=device), 'column_center': torch.zeros((1, 128), device=device),
            'row_radius': axis[1][0][None].to(device), 'column_radius': axis[1][1][None].to(device)}
    perturbed = clean + rows.to(device)[None, None, :, None] + columns.to(device)[None, None, None, :]
    first = observe(item, 'calibrated')['invariant']
    item['image'] = perturbed
    second = observe(item, 'calibrated')['invariant']
    difference = (first - second).abs().max().item()
    if difference > 1e-12:
        raise ValueError('Detector projection broke invariance')
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model.coefficients(first), model.coefficients(second), rtol=0, atol=0)
    model.train()
    output, obs = model_output(model, item, training=True)
    labels = torch.randint(0, 9, (1, 96, 128), device=device)
    loss = training_loss(output, obs, labels, 255, 0.2)
    loss.backward()
    if not torch.isfinite(loss) or not bool(model.head.weight.grad[1::3].abs().sum() > 0):
        raise ValueError('Robust loss failed to update the slope head')
    return {'device': device, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name() if clean.is_cuda else None,
            'copied_encoder_tensors': copied, 'invariance_max_error': difference, 'loss': loss.item(),
            'trainable_parameters': sum(x.numel() for x in model.parameters())}


def orchestrate(run, stage):
    results = {}
    if stage == 'verify':
        run_job(run, 'verification', 'segformer', ['-m', 'passive_thermal.segformer_study', 'check', run])
        return
    if stage == 'evaluate':
        selected = load(run / 'selected.json')
    for dataset in SEGMENTATION:
        for variant in VARIANTS:
            key = f'{dataset}-{variant}'
            command = 'fit' if stage == 'train' else 'test'
            if stage == 'evaluate' and key not in selected:
                raise ValueError(f'Missing validation-selected run: {key}')
            path = run_job(run, 'training' if stage == 'train' else 'results', key,
                           ['-m', 'passive_thermal.segformer_study', command, run,
                            '--dataset', dataset, '--variant', variant])
            values = load(path)
            results[key] = values if stage == 'train' else {
                group: metric for group, metric in values.items() if '/stratum:' not in group}
    if stage == 'train':
        save(run / 'selected.json', results)
    else:
        save(run / 'summary.json', results)
        save(run / 'status.json', {'state': 'complete', 'run_dir': str(run), 'summary': str(run / 'summary.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('verify', 'train', 'evaluate', 'check', 'fit', 'test'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--dataset', choices=SEGMENTATION)
    parser.add_argument('--variant', choices=VARIANTS | MECHANISM_CONTROLS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    config = load(run / 'config.json')
    if args.seed is not None:
        config['seed'] = args.seed
    if args.operation in ('verify', 'train', 'evaluate'):
        try:
            orchestrate(run, args.operation)
        except BaseException:
            path = run / 'status.json'
            state = load(path) if path.exists() else {}
            save(path, {**state, 'state': 'failed'})
            raise
        return
    torch.set_float32_matmul_precision('high')
    if args.operation == 'check':
        result = check(run, config)
    else:
        manifest = Manifest(args.manifest or (run / 'manifests' / f'{args.dataset}.json'))
        if args.operation == 'fit':
            result = fit(run, args, config, manifest)
        else:
            key = f'{args.dataset}-{args.variant}'
            metadata = load(run / 'selected.json')[key]
            with Path(metadata['checkpoint']).open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != metadata['sha256']:
                    raise ValueError('Validation-selected checkpoint changed')
            state = torch.load(metadata['checkpoint'], map_location='cpu', weights_only=True)
            if state['selected_split'] != 'val' or state['key'] != key or state['epoch'] != metadata['selected_epoch']:
                raise ValueError('Checkpoint does not match validation selection')
            model = ThermalSegFormer(manifest.classes, state['variant']).to(config['device'])
            model.load_state_dict(state['weights'])
            result = evaluate(model, manifest, 'test', config)
    save(args.output, result)


if __name__ == '__main__':
    main()
