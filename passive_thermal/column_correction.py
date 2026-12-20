"""Single-frame column offset and gain estimation for the public INFRARED benchmark."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .engine import observe
from .public_destripe import generate_author_default, load_input_manifest, scores
from .run import save_checkpoint
from .study import load, save


ARMS = ('bias', 'affine')
CONDITIONS = ('case0', 'case1')


def digest(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def raster(path):
    with Image.open(path) as image:
        if image.mode != 'L' or image.size != (640, 480):
            raise ValueError(f'Expected native grayscale INFRARED frame: {path}')
        return np.array(image)


def prepare(run, source, reference):
    official = load(reference)
    excluded = {item['clean']['decoded_sha256'] for item in official['pairs']}
    seen = set()
    development = []
    for path in sorted(source.glob('*.png')):
        decoded = sha256(raster(path).tobytes()).hexdigest()
        if decoded in seen:
            raise ValueError(f'Duplicate decoded source: {path}')
        seen.add(decoded)
        if decoded not in excluded:
            development.append({'path': str(path.resolve()), 'sha256': digest(path), 'decoded_sha256': decoded})
    if len(seen) != 100 or len(excluded) != 30 or not excluded.issubset(seen) or len(development) != 70:
        raise ValueError('Expected independent 70/30 decoded-source split')
    development.sort(key=lambda row: sha256(f'RF07-split-42:{row["decoded_sha256"]}'.encode()).hexdigest())
    save(run / 'data.json', {'train': development[14:], 'validation': development[:14],
                             'official_test_manifest': str(reference.resolve()),
                             'official_test_manifest_sha256': digest(reference),
                             'excluded_official_test_count': 30})


def prepare_extra(root, archive_path):
    provenance = load(root / 'ascnet_train' / 'split_provenance.json')
    if digest(archive_path) != provenance['publisher_train_archive_sha256']:
        raise ValueError('Official training archive changed')
    base = load(root / 'data.json')
    reference = Path(base['official_test_manifest'])
    if digest(reference) != base['official_test_manifest_sha256']:
        raise ValueError('Official test manifest changed')
    seen = {row['decoded_sha256'] for key in ('train', 'validation') for row in base[key]}
    seen.update(row['clean']['decoded_sha256'] for row in load(reference)['pairs'])
    folder = root / 'ascnet_train' / 'supplement'
    folder.mkdir(parents=True, exist_ok=True)
    supplement = []
    with ZipFile(archive_path) as archive:
        for index in range(71, 271):
            member = f'All/{index:03}.png'
            content = archive.read(member)
            with Image.open(BytesIO(content)) as image:
                if image.mode != 'L' or image.size != (640, 480):
                    continue
                decoded = sha256(image.tobytes()).hexdigest()
            if decoded in seen:
                continue
            seen.add(decoded)
            path = folder / f'{index:03}.png'
            path.write_bytes(content)
            supplement.append({'path': str(path.resolve()), 'sha256': sha256(content).hexdigest(),
                               'decoded_sha256': decoded, 'publisher_member': member})
    if not supplement:
        raise ValueError('No extra compatible public training images')
    save(root / 'training_extra.json', supplement)
    print(f'Additional verified 640x480 8-bit training sources: {len(supplement)}')


class ColumnCorrector(nn.Module):
    """Use horizontal neighborhood agreement as evidence for each column."""

    def __init__(self, arm, width, evidence='blocks', parameterization='direct'):
        super().__init__()
        self.arm = arm
        self.evidence = evidence
        self.parameterization = parameterization
        self.net = nn.Sequential(
            nn.Conv1d(5 * 8, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, dilation=2, padding=4), nn.GELU(),
            nn.Conv1d(width, width, 5, dilation=4, padding=8), nn.GELU(),
            nn.Conv1d(width, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, image):
        # A nearby scene row should agree on both sides of a column unless it
        # crosses a physical boundary. Center pixels never enter the proxy.
        height, width = image.shape[-2:]
        pad = F.pad(image, (4, 4, 0, 0), mode='reflect')
        left = F.avg_pool2d(pad[..., :width + 3], (1, 4), stride=1)
        right = F.avg_pool2d(pad[..., 5:], (1, 4), stride=1)
        reference = (left + right) / 2
        disagreement = (left - right).abs()
        usable = ((image > 0) & (image < 1)).float()
        signal = torch.cat((image, reference, disagreement, usable), dim=1)
        bands = (*signal.tensor_split(4, dim=-2), signal)
        blocks = []
        for band in bands:
            observed, proxy, difference, mask = band.unbind(1)
            weight = mask / (0.04 + difference)
            if self.evidence == 'equal':
                weight = mask
            weight = weight / weight.sum(-2, keepdim=True).clamp_min(1e-5)
            center = (weight * proxy).sum(-2, keepdim=True)
            residual = observed - proxy
            delta = (residual * weight).sum(-2, keepdim=True)
            variance = (weight * (proxy - center).square()).sum(-2)
            cross = (weight * (proxy - center) * (residual - delta)).sum(-2)
            derivative = (observed[:, 1:] - observed[:, :-1]).abs().mean(-2)
            if self.evidence == 'gradient':
                relative_weights = torch.minimum(weight[:, 1:], weight[:, :-1])
                proxy_diff = proxy[:, 1:] - proxy[:, :-1]
                delta_diff = (observed[:, 1:] - observed[:, :-1]) - proxy_diff
                texture = (relative_weights * proxy_diff.square()).sum(-2)
                derivative = ((relative_weights * proxy_diff * delta_diff).sum(-2) / (texture + 1e-4)).clamp(-1, 1)
            blocks.append(torch.stack((
                center.squeeze(-2), variance.clamp_min(0).sqrt(), delta.squeeze(-2),
                (cross / (variance + 0.0025)).clamp(-1, 1),
                (weight * residual.square()).sum(-2).clamp_min(0).sqrt(),
                derivative, difference.mean(-2), mask.mean(-2),
            ), dim=1))
        return torch.cat(blocks, dim=1)

    def forward(self, image):
        features = self.features(image)
        shifts = self.net(features).tanh()
        bias = shifts[:, 0] * 0.4
        gain_delta = shifts[:, 1] * 0.5 if self.arm == 'affine' else torch.zeros_like(bias)
        anchor = features[:, -8]
        if self.parameterization == 'centered':
            bias = bias - gain_delta * anchor
        restored = (image - bias[:, None, None, :]) / (1 + gain_delta[:, None, None, :])
        return restored, bias, gain_delta, anchor


def perturb(clean, condition, rng):
    batch, _, _, width = clean.shape
    sigmas = rng.uniform(.02, .08, (batch, 2, 1))
    noise = rng.normal(size=(batch, 2, width)) * sigmas
    bias = torch.as_tensor(noise[:, 0], device=clean.device, dtype=clean.dtype)
    gain = torch.as_tensor(noise[:, 1], device=clean.device, dtype=clean.dtype)
    if condition == 'case0':
        gain.zero_()
    return quantize(clean * (1 + gain[:, None, None, :]) + bias[:, None, None, :]), bias, gain


def quantize(value):
    return (value.clamp(0, 1) * 255).floor() / 255


def offset_median(image):
    batch, _, height, width = image.shape
    rows = torch.zeros((batch, height), dtype=torch.float64, device=image.device)
    cols = torch.zeros((batch, width), dtype=torch.float64, device=image.device)
    return observe(dict(image=image, row_center=rows, column_center=cols,
                        row_radius=rows, column_radius=cols,
                        supported=torch.zeros(batch, dtype=torch.bool, device=image.device)), 'highpass')['restored']


def window(device):
    grid = torch.arange(-5, 6, dtype=torch.float32, device=device)
    line = (-grid.square() / (2 * 1.5**2)).exp()
    line /= line.sum()
    return torch.outer(line, line)[None, None]


def load_development(root, split, device='cpu', *, extra_train=False):
    data = load(root / 'data.json')
    rows = data[split]
    if split == 'train' and extra_train:
        rows = rows + load(root / 'training_extra.json')
        hashes = [row['decoded_sha256'] for row in rows]
        bans = {row['decoded_sha256'] for row in data['validation']}
        bans.update(row['clean']['decoded_sha256'] for row in load(Path(data['official_test_manifest']))['pairs'])
        if len(set(hashes)) != len(hashes) or bans.intersection(hashes):
            raise ValueError('Supplement overlaps validation or official test sources')
    items = []
    for row in rows:
        if digest(row['path']) != row['sha256']:
            raise ValueError(f'Public source changed: {row["path"]}')
        items.append(raster(row['path']))
    return torch.from_numpy(np.stack(items)).to(device=device, dtype=torch.float32)[:, None] / 255


def validation_cases(root, cfg):
    clean = load_development(root, 'validation', cfg['device'])
    cases = {}
    for index, condition in enumerate(CONDITIONS):
        observed, bias, gain = perturb(clean, condition, np.random.default_rng(cfg['validation_seed'] + index))
        cases[condition] = list(zip(clean.split(1), observed.split(1), bias.split(1), gain.split(1), strict=True))
    return clean, cases


def oracle(clean, observed, affine):
    """Ground-truth diagnostic only, computed on nonsaturated observations."""
    keep = ((observed > 0) & (observed < 1)).to(torch.float64)
    weight = keep / keep.sum(-2, keepdim=True).clamp_min(1)
    average_x = (weight * clean).sum(-2, keepdim=True)
    average_y = (weight * observed).sum(-2, keepdim=True)
    variance = (weight * (clean - average_x).square()).sum(-2, keepdim=True)
    cross = (weight * (clean - average_x) * (observed - average_y)).sum(-2, keepdim=True)
    gain = torch.where(variance > 1e-8, cross / variance.clamp_min(1e-8), 1).clamp(.5, 1.5)
    if not affine:
        gain = torch.ones_like(gain)
    bias = average_y - gain * average_x
    return (observed - bias) / gain


def aggregate(rows):
    return {key: float(np.mean([row[key] for row in rows if row[key] is not None]))
            for key in ('psnr', 'ssim', 'mse')}


@torch.inference_mode()
def validation(root, cfg, model=None, *, diagnostic=False):
    clean, cases = validation_cases(root, cfg)
    kernel = window(cfg['device'])
    distributions = {}
    estimates = {}
    for condition, pairs in cases.items():
        rows = []
        errors = []
        for source, observed, bias_true, gain_true in pairs:
            if model is None:
                preds = {'highpass': offset_median(observed), 'identity': observed}
            else:
                adjusted, bias, gain, anchor = model(observed)
                preds = {'candidate': adjusted}
                level_error = (bias - bias_true) + (gain - gain_true) * anchor
                errors.append([level_error.abs().mean().item(), (gain - gain_true).abs().mean().item()])
            if diagnostic:
                preds.update(oracle_bias=oracle(source, observed, False), oracle_affine=oracle(source, observed, True))
            rows.append({key: scores(pred, source, kernel) for key, pred in preds.items()})
        distributions[condition] = {name: aggregate([row[name] for row in rows]) for name in rows[0]}
        if errors:
            estimates[condition] = dict(zip(('anchor_offset_mae', 'gain_mae'), np.mean(errors, axis=0).tolist(), strict=True))
    mae = None
    if model is not None:
        mae = float(np.mean([(model(source)[0].clamp(0, 1) - source).abs().mean().item()
                             for source in clean.split(1)]))
    return {'cases': distributions, 'clean_mae': mae, 'parameter_errors': estimates}


def sample_patches(images, rng, batch, height, width, device):
    _, _, total_height, total_width = images.shape
    patches = []
    for _ in range(batch):
        index = int(rng.integers(len(images)))
        y = int(rng.integers(1 + total_height - height))
        x = int(rng.integers(1 + total_width - width))
        patches.append(images[index, :, y:y + height, x:x + width])
    return torch.stack(patches).to(device)


def fit(root, run, cfg, arm):
    seed = cfg['seed']
    torch.manual_seed(seed)
    model = ColumnCorrector(arm, cfg['width'], cfg['evidence'], cfg.get('parameterization', 'direct')).to(cfg['device'])
    images = load_development(root, 'train', extra_train=cfg.get('extra_train', False))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    history, best = [], float('-inf')
    checkpoint = run / 'weights' / f'{arm}.pt'
    recovery = run / 'weights' / f'{arm}-last.pt'
    if recovery.exists():
        last = torch.load(recovery, weights_only=True, map_location='cpu')
        history, best = last['history'], last['best']
        model.load_state_dict(last['weights'], strict=True)
        optimizer.load_state_dict(last['optimizer'])
    started = time.perf_counter()
    for epoch in range(len(history), cfg['epochs']):
        rng = np.random.default_rng(seed + epoch * 19)
        model.train()
        losses = []
        for step in range(cfg['steps']):
            clean = sample_patches(images, rng, cfg['batch_size'], *cfg['patch'], cfg['device'])
            condition = ('clean', 'case0', 'case1', 'case1')[step % 4]
            if condition == 'clean':
                observed = clean
                bias = gain = torch.zeros_like(clean[:, 0, 0])
            else:
                observed, bias, gain = perturb(clean, condition, rng)
            restored, predicted_bias, predicted_gain, anchor = model(observed)
            if arm == 'bias':
                bias = bias + gain * clean.mean(-2)[:, 0]
            bias_error = predicted_bias - bias
            if arm == 'affine' and model.parameterization == 'centered':
                bias_error = bias_error + (predicted_gain - gain) * anchor
            loss = F.l1_loss(restored, clean) + cfg['param_weight'] * bias_error.abs().mean()
            if arm == 'affine':
                loss = loss + cfg['param_weight'] * .5 * F.l1_loss(predicted_gain, gain)
            if condition == 'clean':
                loss *= cfg['clean_weight']
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at {arm} epoch {epoch + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        result = validation(root, cfg, model)
        quality = float(np.mean([result['cases'][name]['candidate']['psnr'] for name in CONDITIONS]))
        quality -= cfg['clean_penalty'] * max(0.0, result['clean_mae'] - cfg['max_clean_mae'])
        history.append({'epoch': epoch + 1, 'loss': float(np.mean(losses)), 'validation': result,
                        'selection_metric': quality,
                        'seconds': (history[-1]['seconds'] if history else 0.0) + time.perf_counter() - started})
        started = time.perf_counter()
        print(f'{arm} epoch {epoch + 1}/{cfg["epochs"]} loss={history[-1]["loss"]:.5f} '
              f'val_psnr_score={quality:.3f} clean_mae={result["clean_mae"]:.5f}', flush=True)
        if quality > best:
            best = quality
            save_checkpoint({'weights': model.state_dict(), 'arm': arm, 'epoch': epoch + 1,
                             'config': cfg, 'validation': result}, checkpoint)
        save_checkpoint({'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'history': history, 'best': best}, recovery)
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    return {'selected_epoch': state['epoch'], 'checkpoint': str(checkpoint), 'sha256': digest(checkpoint),
            'best': state['validation'], 'history': history}


@torch.inference_mode()
def test(root, checkpoint_dir, selected, reference_dir, output_device):
    source = load(root / 'data.json')
    current = reference_dir / 'input_manifest.json'
    if digest(current) != source['official_test_manifest_sha256']:
        raise ValueError('Official test manifest changed')
    reference = load_input_manifest(reference_dir)
    models = {}
    for arm, choice in selected.items():
        path = checkpoint_dir / 'weights' / f'{arm}.pt'
        if digest(path) != choice['sha256']:
            raise ValueError(f'Frozen checkpoint changed: {arm}')
        state = torch.load(path, weights_only=True, map_location='cpu')
        model = ColumnCorrector(arm, state['config']['width'], state['config']['evidence'],
                                state['config'].get('parameterization', 'direct')).to(output_device).eval()
        model.load_state_dict(state['weights'], strict=True)
        models[arm] = model
    kernel = window(output_device)
    pairs = []
    rng = np.random.RandomState(42)
    for entry in reference['pairs']:
        images = {}
        for key in ('clean', 'observed'):
            path = reference_dir / entry[key]['path']
            images[key] = torch.from_numpy(raster(path)).to(output_device, torch.float32)[None, None] / 255
        clean = images['clean']
        generated, _ = generate_author_default(clean, rng)
        row = {'id': entry['id']}
        for name, observed in (('archived', images['observed']), ('generated_script', generated)):
            row[name] = {arm: scores(model(observed)[0], clean, kernel) for arm, model in models.items()}
        pairs.append(row)
        print(f'official paired {len(pairs)}/{len(reference["pairs"])}', flush=True)
    return {'per_image': pairs, 'means': {name: {arm: aggregate([pair[name][arm] for pair in pairs])
                                               for arm in models}
                                         for name in ('archived', 'generated_script')}}


def check(root, cfg):
    torch.manual_seed(cfg['seed'])
    batch = torch.rand((2, 1, 48, 56), device=cfg['device'])
    for name in ARMS:
        model = ColumnCorrector(name, cfg['width'], cfg['evidence'], cfg.get('parameterization', 'direct')).to(cfg['device'])
        recovered, bias, gain, _ = model(batch)
        if not torch.equal(recovered, batch) or not torch.isfinite(bias).all() or not torch.isfinite(gain).all():
            raise ValueError('Identity initialization is inconsistent')
        (recovered - (batch + .02)).abs().mean().backward()
        if model.net[-1].bias.grad[0].item() == 0:
            raise ValueError('Calibration head did not receive gradient')
    return validation(root, cfg, diagnostic=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'prepare-extra', 'check', 'fit', 'test'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.root, args.source, args.reference)
        return
    if args.mode == 'prepare-extra':
        prepare_extra(args.root, args.source)
        return
    cfg = load(args.run / 'config.json')
    torch.set_num_threads(2)
    if args.mode == 'check':
        output = check(args.root, cfg)
    elif args.mode == 'fit':
        output = fit(args.root, args.run, cfg, args.arm)
    else:
        selection = load(args.run / 'decision_metrics.json')
        if not selection['promotion_candidates']:
            raise ValueError('Official test requires validation promotion')
        output = test(args.root, args.run, selection['arms'], args.reference, cfg['device'])
    save(args.output, output)


if __name__ == '__main__':
    main()
