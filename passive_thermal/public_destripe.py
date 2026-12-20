"""Evaluate on the published ASCNet INFRARED Gaussian image pairs."""

import argparse
import ast
import hashlib
import importlib
import importlib.machinery
import json
import math
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .engine import observe


COMMIT = '29f95c0079e4402902f4fdc9225f4beb3c4c4650'
ASSET_HASHES = {
    'official-source.zip': '71ef154ab9ef8b530f54bf9a5bd6d30fc06cecbe0b87942cc65c53cbdb1172d1',
    'official-weight.download': '45d1e90140565d3853f97212f0d1c391017463b9976f3f7198d1cc04e28b9349',
    'official-test.download': '5411a034c75573789bb9040d589c6bbacd2e6a144227ea4ee4bdc3e0ebacf855',
    'pytorch_wavelets-1.3.0-py3-none-any.whl': 'e4f8635872370d8de640ef7548edef4ef60d5c565553c463210e939c7901ee69',
    'pywavelets-1.9.0-cp314-cp314-win_amd64.whl': '7e57792bde40e331d6cc65458e5970fd814dba18cfc4e9add9d051e901a7b7c7',
}
AUTHOR_ARCHITECTURE = {
    'double_conv', 'single_conv', 'conv11', 'ChannelPool', 'Basic', 'CALayer',
    'spatial_attn_layer', 'RCSSC', 'New_block', 'ASCNet',
}
METHOD_CENTERS = {
    'radflow_nominal_no_calibration': 'calibrated',
    'highpass': 'highpass',
    'project': 'projected',
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_input_manifest(asset_dir):
    for filename, expected in ASSET_HASHES.items():
        if sha256(asset_dir / filename) != expected:
            raise ValueError(f'ASCNet asset hash mismatch: {filename}')
    manifest = json.loads((asset_dir / 'input_manifest.json').read_text(encoding='utf-8'))
    if manifest['commit'] != COMMIT or manifest['asset_sha256'] != ASSET_HASHES:
        raise ValueError('ASCNet input manifest does not match the reviewed assets')
    pairs = manifest['pairs']
    if [row['id'] for row in pairs] != [f'{number:03}' for number in range(16, 46)]:
        raise ValueError('Expected the 30 verified INFRARED test IDs')
    for row in pairs:
        for key, directory in [('clean', 'Groundtruth'), ('observed', 'Gauss')]:
            expected_path = f'testdata/{directory}/{row["id"]}.png'
            if row[key]['path'] != expected_path or sha256(asset_dir / expected_path) != row[key]['sha256']:
                raise ValueError(f'ASCNet image pair mismatch: {expected_path}')
    return manifest


def author_ascnet(asset_dir, device, *, pretrained=True):
    dependency_dir = (asset_dir / 'dependencies').resolve()
    for filename in ASSET_HASHES:
        if filename.endswith('.whl'):
            if sha256(asset_dir / filename) != ASSET_HASHES[filename]:
                raise ValueError(f'ASCNet dependency hash mismatch: {filename}')
            with zipfile.ZipFile(asset_dir / filename) as wheel:
                for member in wheel.infolist():
                    if not member.is_dir() and (dependency_dir / member.filename).read_bytes() != wheel.read(member):
                        raise ValueError(f'ASCNet dependency payload mismatch: {member.filename}')

    # Only the transform2d submodule is used by ASCNet. The wheel's top-level
    # initializer imports the unrelated DTCWT component and legacy pkg_resources.
    namespace = types.ModuleType('pytorch_wavelets')
    namespace.__path__ = [str(dependency_dir / 'pytorch_wavelets')]
    namespace.__spec__ = importlib.machinery.ModuleSpec(namespace.__name__, loader=None, is_package=True)
    namespace.__spec__.submodule_search_locations = namespace.__path__
    sys.modules[namespace.__name__] = namespace
    sys.path.insert(0, str(dependency_dir))
    try:
        transform = importlib.import_module('pytorch_wavelets.dwt.transform2d')
    finally:
        sys.path.pop(0)

    # Load only the reviewed model definitions. The publisher's test script also
    # imports LPIPS and uses an unrestricted torch.load, neither is needed here.
    member = f'ASCNet-{COMMIT}/model/ASCNet.py'
    if sha256(asset_dir / 'official-source.zip') != ASSET_HASHES['official-source.zip']:
        raise ValueError('ASCNet source archive hash mismatch')
    with zipfile.ZipFile(asset_dir / 'official-source.zip') as source:
        tree = ast.parse(source.read(member), filename=member)
    definitions = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in AUTHOR_ARCHITECTURE]
    if {node.name for node in definitions} != AUTHOR_ARCHITECTURE:
        raise ValueError('Missing required classes in ASCNet author source')
    scope = {'torch': torch, 'nn': nn, 'F': F, 'DWTForward': transform.DWTForward,
             'DWTInverse': transform.DWTInverse, '__name__': 'ascnet_author_architecture'}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), member, 'exec'), scope)
    model = scope['ASCNet'](1, 1, feats=32)
    if not pretrained:
        return model.to(device)
    state = torch.load(asset_dir / 'official-weight.download', map_location='cpu', weights_only=True)
    if not state or not all(key.startswith('module.') and isinstance(value, torch.Tensor)
                            for key, value in state.items()):
        raise ValueError('Unexpected ASCNet DataParallel checkpoint schema')
    model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()}, strict=True)
    return model.to(device).eval()


def read_image(path, device):
    with Image.open(path) as image:
        if image.mode != 'L' or image.size != (640, 480):
            raise ValueError(f'Expected the released native grayscale frame: {path}')
        pixels = np.array(image, dtype=np.float32) / np.float32(255)
    return torch.from_numpy(pixels)[None, None].to(device)


def scores(restored, clean, window):
    restored = restored.clamp(0, 1).to(torch.float32)
    # ASCNet uses skimage PSNR with data_range=1, before any uint8 re-encoding.
    squared_error = (restored - clean).square()
    mse = squared_error.mean(dtype=torch.float64).item()
    psnr = -10 * math.log10(mse) if mse else None

    # ASCNet utils.py averages SSIM over the full image, with zero padding.
    def filtered(value):
        return F.conv2d(value, window, padding=5)

    clean_mean, restored_mean = filtered(clean), filtered(restored)
    clean_square, restored_square = clean_mean.square(), restored_mean.square()
    means_product = clean_mean * restored_mean
    clean_var = filtered(clean.square()) - clean_square
    restored_var = filtered(restored.square()) - restored_square
    covariance = filtered(clean * restored) - means_product
    ssim = ((2 * means_product + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
            / ((clean_square + restored_square + 0.01 ** 2) * (clean_var + restored_var + 0.03 ** 2)))
    return {'psnr': psnr, 'ssim': ssim.mean().item(), 'mse': mse}


def generate_author_default(clean, rng, *, return_coefficients=False):
    """Port the pinned addnoise_clip_gauss.py default case and uint8 write."""
    clean_pixels = clean[0, 0].cpu().numpy()
    sigma_offset, sigma_gain = rng.uniform(.02, .08, size=2)
    offset = rng.normal(0, sigma_offset, clean_pixels.shape[1])
    gain = rng.normal(0, sigma_gain, clean_pixels.shape[1])
    degraded = offset + gain * clean_pixels + clean_pixels
    encoded = np.clip(degraded * 255, 0, 255).astype(np.uint8)
    normalized = torch.from_numpy(encoded.astype(np.float32) / np.float32(255))
    observed = normalized[None,None].to(clean.device)
    metadata = {
        'sigma_offset': float(sigma_offset), 'sigma_gain': float(sigma_gain),
        'decoded_uint8_sha256': hashlib.sha256(encoded.tobytes()).hexdigest(),
    }
    if return_coefficients:
        physical = torch.as_tensor(np.stack((1+gain,offset)),device=clean.device,dtype=clean.dtype)
        slope,intercept = (value[None,None,None,:] for value in physical)
        return observed,metadata,slope,intercept
    return observed,metadata


def score_methods(model, clean, observed, window, pair_id):
    _, _, height, width = observed.shape
    device = observed.device
    zeros_r = torch.zeros((1, height), device=device, dtype=torch.float64)
    zeros_c = torch.zeros((1, width), device=device, dtype=torch.float64)
    sample = {'image': observed, 'row_center': zeros_r, 'column_center': zeros_c,
              'row_radius': zeros_r, 'column_radius': zeros_c,
              'supported': torch.tensor([False], device=device)}
    predictions = {'ascnet_official': model(observed), 'identity': observed}
    for name, center in METHOD_CENTERS.items():
        predictions[name] = observe(sample, center)['restored']
    if not torch.equal(predictions['radflow_nominal_no_calibration'], observed):
        raise RuntimeError('Zero independent calibration should reduce the nominal output to identity')
    if any(restored.shape != clean.shape or not torch.isfinite(restored).all()
           for restored in predictions.values()):
        raise RuntimeError(f'Invalid prediction on source ID {pair_id}')
    return {name: scores(restored, clean, window) for name, restored in predictions.items()}


def average_scores(rows):
    means = {}
    for name in rows[0]['methods']:
        method_rows = [row['methods'][name] for row in rows]
        infinite_psnr = sum(metric['psnr'] is None for metric in method_rows)
        means[name] = {
            'samples': len(method_rows),
            'psnr': None if infinite_psnr else sum(metric['psnr'] for metric in method_rows) / len(method_rows),
            'psnr_infinite_samples': infinite_psnr,
            'ssim': sum(metric['ssim'] for metric in method_rows) / len(method_rows),
        }
    return means


@torch.inference_mode()
def evaluate(asset_dir, device):
    manifest = load_input_manifest(asset_dir)
    model = author_ascnet(asset_dir, device)
    direction = torch.tensor([math.exp(-offset ** 2 / (2 * 1.5 ** 2)) for offset in range(-5, 6)],
                             device=device, dtype=torch.float32)
    direction = direction / direction.sum()
    window = torch.outer(direction, direction)[None, None]
    rows = []
    generated_rows = []
    seed = 42
    rng = np.random.RandomState(seed)
    for pair in manifest['pairs']:
        clean = read_image(asset_dir / pair['clean']['path'], device)
        observed = read_image(asset_dir / pair['observed']['path'], device)
        identity = {'id': pair['id'], 'rf02_source': pair['rf02_source']}
        rows.append({**identity, 'methods': score_methods(model, clean, observed, window, pair['id'])})
        generated, degradation = generate_author_default(clean, rng)
        generated_rows.append({**identity, 'degradation': degradation,
                               'methods': score_methods(model, clean, generated, window, pair['id'])})
        print(f'destripe {len(rows)}/{len(manifest["pairs"])} {pair["id"]}', flush=True)

    author_reference = {'psnr': 40.10, 'ssim': 0.9889}
    return {
        'methods': average_scores(rows), 'per_image': rows,
        'generated_script': {
            'methods': average_scores(generated_rows), 'per_image': generated_rows,
            'script': f'https://github.com/xdFai/ASCNet/blob/{COMMIT}/addnoise_clip_gauss.py',
            'case': 1, 'seed': seed, 'order': 'Ascending published INFRARED IDs 016–045',
            'inputs': 'Separate regenerated images. Independent column gain and offset standard '
                      'deviations U(0.02, 0.08) per image. Float64 sum, multiply by 255, clip to '
                      '[0,255], truncate to uint8 and decode linearly. Equivalent to lossless PNG round-trip.',
        },
        'paper_table_i_gaussian_infrared_reference': author_reference,
        'provenance': {'manifest': 'ascnet/input_manifest.json', 'commit': COMMIT,
                       'asset_sha256': ASSET_HASHES, 'test_ids': [row['id'] for row in rows]},
        'protocol': {
            'dataset': 'ASCNet-published INFRARED test subset, 30 images at native 640x480',
            'inputs': 'Official archived Gaussian degraded PNGs and their source PNGs. No regeneration.',
            'domain': '8-bit synthetic restoration pairs. No independently captured clean thermal reference.',
            'generator_note': 'Paper describes Gaussian stripe noise. Current author script defaults to '
                              'case 1 (column additive and multiplicative); exact generation settings for '
                              'the archived files are unverified. Generated scores appear only in generated_script.',
            'metrics': 'ASCNet author PSNR range 1, SSIM Gaussian window 11 (sigma 1.5) with zero-padding, '
                       'mean across the same 30 images. Predictions clipped to [0,1] before scoring.',
            'calibration': 'No independent calibration supplied. RadFlow nominal equals identity.',
            'device': str(device),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runpath', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    result = evaluate(args.runpath.resolve() / 'ascnet', torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
