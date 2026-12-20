"""Run the 04 study on verified local passive thermal data."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

from .data import Manifest


STRENGTHS = (0.02, 0.04, 0.06)
SEGMENTATION = ('mfnet', 'fmb', 'soda')
CORRECTION = ('infrared100', 'dls', 'flir')
MODELS = {
    'axial': ('axial', 'calibrated', '0.2', ()),
    'axial-no-margin': ('axial', 'calibrated', '0', ()),
    'raw': ('raw', 'zero', '0', ('--nominal-training',)),
    'augment': ('augment', 'zero', '0', ('--respect-manifest-strength',)),
    'project': ('project', 'zero', '0', ()),
    'restore': ('restore', 'highpass', '0', ()),
}
CENTERS = ('calibrated', 'highpass', 'projected')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def names(path):
    return [name for name in path.read_text(encoding='utf-8-sig').split() if name]


def ordered_holdout(ids, dataset):
    blocks = defaultdict(list)
    for name in ids:
        number = int(re.search(r'\d+$', name).group())
        blocks[number // 25].append(name)
    order = sorted(blocks, key=lambda block: sha256(f'{dataset}:val:42:{block}'.encode()).digest())
    val = set()
    for block in order:
        val.update(blocks[block])
        if len(val) >= 0.15 * len(ids):
            break
    return [name for name in ids if name not in val], sorted(val)


def file_index(directory, pattern):
    return {path.stem: path for path in sorted(directory.glob(pattern))}


def isolate_soda(groups):
    owners = {}
    kept = {}
    dropped = []
    for split in ('test', 'val', 'train'):
        kept[split] = []
        for row in groups[split]:
            identity, thermal, _ = row
            with Image.open(thermal) as image:
                fingerprint = sha256(image.tobytes()).digest()
            owner = owners.setdefault(fingerprint, (split, identity))
            if owner[0] == split:
                kept[split].append(row)
            else:
                dropped.append({'split': split, 'id': identity, 'retained_split': owner[0],
                                'retained_id': owner[1], 'decoded_sha256': fingerprint.hex()})
    return {split: kept[split] for split in groups}, dropped


def segmentation_sources(root):
    mfnet = root / 'MFNet' / 'MFNet'
    yield 'mfnet', {
        split: [(name, mfnet / 'Thermal' / f'{name}.png', mfnet / 'Label' / f'{name}.png')
                for name in names(mfnet / f'{split}.txt') if not name.endswith('_flip')]
        for split in ('train', 'val', 'test')
    }, (640, 480), 9, None, (784, 392, 393)

    fmb = root / 'FMB'
    images = {split: file_index(fmb / split / 'Thermal', '*.png') for split in ('train', 'test')}
    labels = {split: file_index(fmb / split / 'Label', '*.png') for split in ('train', 'test')}
    if len(images['train']) != 1220 or any(images[split].keys() != labels[split].keys() for split in images):
        raise ValueError('FMB thermal/label sets do not match the verified release layout')
    train, val = ordered_holdout(images['train'], 'fmb')
    yield 'fmb', {
        split: [(name, images[origin][name], labels[origin][name]) for name in ids]
        for split, origin, ids in (('train', 'train', train), ('val', 'train', val),
                                   ('test', 'test', images['test']))
    }, (800, 600), 15, None, (len(train), len(val), 280)

    soda = root / 'SODA' / 'InfraredSemanticLabel'
    official_train = names(soda / 'train_infrared.txt')
    if len(official_train) != 1168 or len((soda / 'class_names.txt').read_text(encoding='utf-8').splitlines()) != 21:
        raise ValueError('SODA class or training count changed')
    train, val = ordered_holdout(official_train, 'soda')
    images = file_index(soda / 'JPEGImages', '*.jpg')
    images.update(file_index(soda / 'Thermal_overrides', '*.png'))
    yield 'soda', {
        split: [(name, images[name], soda / 'SegmentationClassOne' / f'{name}.png') for name in ids]
        for split, ids in (('train', train), ('val', val), ('test', names(soda / 'test_infrared.txt')))
    }, (640, 480), 21, None, (len(train), len(val), 1000)


def condition(strength):
    return 'observed' if strength is None else f'stripe-{strength:.2f}'


def record(name, split, path, dataset, strength=None, **fields):
    mode = 'observed' if strength is None else 'synthetic'
    group = condition(strength)
    result = {'id': f'{split}:{name}:{group}', 'source_id': name, 'split': split, 'image': str(path),
              'encoding': 'thermal8', 'full_scale': 255, 'session': f'{dataset}:unknown',
              'mode': mode, 'condition': group, **fields}
    if strength is not None:
        result.update(strength=strength, template=f'{dataset}:{split}:{name}:{strength:.2f}')
    return result


def segmentation_manifest(out, name, groups, size, classes, index_map, expected):
    counts = tuple(len(group) for group in groups.values())
    if counts != expected:
        raise ValueError(f'{name} expected {expected}, received {counts}')
    fingerprints = {}
    records = []
    summary = {}
    threshold = None
    for split, group in groups.items():
        ids = set()
        histogram = np.zeros(len(index_map) if index_map else classes, dtype=np.int64)
        axial = {}
        for identity, thermal, label in group:
            if identity in ids:
                raise ValueError(f'Duplicate source ID in {name} {split}: {identity}')
            ids.add(identity)
            with Image.open(thermal) as image:
                if image.mode != 'L' or image.size != size:
                    raise ValueError(f'Unexpected thermal input: {thermal}, {image.mode}, {image.size}')
                pixels = np.asarray(image)
            decoded = sha256(pixels.tobytes()).digest()
            if fingerprints.setdefault(decoded, split) != split:
                raise ValueError(f'Decoded thermal image crosses splits: {thermal}')
            with Image.open(label) as image:
                if image.mode not in ('L', 'P') or image.size != size:
                    raise ValueError(f'Unexpected label grid or encoding: {label}')
                values = np.bincount(np.asarray(image).reshape(-1), minlength=len(histogram))
            if values.size != histogram.size:
                raise ValueError(f'Unexpected label IDs: {label}')
            histogram += values
            axial[identity] = float((pixels.mean(0).var() + pixels.mean(1).var()) ** 0.5 / 255)
        if split == 'train':
            threshold = float(np.median(list(axial.values())))
        for index, (identity, thermal, label) in enumerate(group):
            if split == 'train':
                strengths = ((None, 0.02, 0.04, None)[index % 4],)
            else:
                strengths = (None, *STRENGTHS[:2]) if split == 'val' else (None, *STRENGTHS)
            for strength in strengths:
                records.append(record(identity, split, thermal, name, strength, label=str(label),
                                      stratum='axial-high' if axial[identity] >= threshold else 'axial-low'))
        summary[split] = {'sources': len(group), 'native_label_counts': histogram.tolist(),
                          'cases': dict(Counter(row['condition'] for row in records if row['split'] == split))}
    payload = {'num_classes': classes, 'ignore_index': 255, 'records': records}
    if name == 'fmb':
        payload['report_without_background'] = True
    if index_map is not None:
        payload['index_map'] = index_map
    save(out, payload)
    Manifest(out)
    return {'input': 'u8 single channel / 255', 'size_wh': size, 'classes': classes,
            'ignore': 255, 'native_label_index_map': index_map, 'train_axial_rms_median': threshold, 'splits': summary}


def correction_manifests(root, run):
    summaries = {}
    for name, directory, strengths in (
        ('infrared100', root / 'INFRARED100' / 'Thermal', STRENGTHS),
        ('dls', root / 'DLS-NUC_thermal_test' / 'Thermal', (None,)),
        ('flir', root / 'FLIR-ADAS-v2' / 'video_thermal_test' / 'analyticsData', (None,)),
    ):
        rows, modes, dimensions = [], Counter(), Counter()
        lower, upper = float('inf'), 0
        for path in sorted(file_index(directory, '*.tiff' if name == 'flir' else '*.png').values()):
            with Image.open(path) as image:
                modes[image.mode] += 1
                if name == 'flir' and image.mode == 'L':
                    continue
                raw = name == 'flir'
                if image.mode not in (('I;16', 'I;16L', 'I;16B') if raw else ('L',)):
                    raise ValueError(f'Unexpected correction input encoding: {path}')
                values = np.asarray(image)
                low, high = int(values.min()), int(values.max())
                scale = 16383 if raw else 255
                if low < 0 or high > scale or values.ndim != 2:
                    raise ValueError(f'Unexpected correction input scale: {path}, range {low}..{high}')
                dimensions[f'{image.width}x{image.height}'] += 1
                lower, upper = min(lower, low), max(upper, high)
            extra = {'encoding': 'thermal_raw', 'full_scale': scale,
                     'session': path.stem.split('-frame-')[0]} if raw else {}
            for strength in strengths:
                rows.append(record(path.stem, 'test', path, name, strength, **extra))
        if len({row['source_id'] for row in rows}) != {'infrared100': 100, 'dls': 20, 'flir': 2151}[name]:
            raise ValueError(f'Unexpected verified frame count for {name}: {modes}')
        out = run / 'manifests' / f'{name}.json'
        save(out, {'records': rows})
        Manifest(out)
        summaries[name] = {'source_modes': dict(modes), 'evaluated_sizes': dict(dimensions),
                           'included_range': [lower, upper], 'full_scale': scale, 'records': len(rows)}
        print(f'Checked correction dataset {name}: {len(rows)} records', flush=True)
    return summaries


def prepare(root, run):
    preflight = {}
    for name, groups, size, classes, index_map, expected in segmentation_sources(root):
        original_counts = dict(zip(groups, expected, strict=True))
        excluded = []
        if name == 'soda':
            if tuple(map(len, groups.values())) != expected:
                raise ValueError('Unexpected SODA released lists')
            groups, excluded = isolate_soda(groups)
            expected = tuple(map(len, groups.values()))
        preflight[name] = segmentation_manifest(run / 'manifests' / f'{name}.json', name,
                                                 groups, size, classes, index_map, expected)
        preflight[name].update(before_decoded_duplicate_filter=original_counts, excluded_decoded_duplicates=excluded)
        print(f'Checked segmentation dataset {name}: {expected}', flush=True)
    preflight.update(correction_manifests(root, run))
    save(run / 'preflight.json', preflight)
    source = run / 'source' / 'passive_thermal'
    source.mkdir(parents=True, exist_ok=True)
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path, source / path.name)
    save(run / 'config.json', {
        'design': '04_RadFlow被动热红外方案迭代.md', 'data_root': str(root), 'device': 'cuda',
        'seed': 42, 'epochs': 10, 'optimizer': 'AdamW', 'learning_rate': 0.001,
        'models': MODELS, 'correction_centers': CENTERS, 'strengths': STRENGTHS,
        'validation': 'MFNet official; FMB/SODA contiguous 25-ID blocks from official train; SODA deduplicated across splits with test > val > train priority',
        'selection': 'pooled validation mIoU; first epoch wins ties; finish all selection before final test',
        'training_strengths': [None, 0.02, 0.04], 'validation_strengths': [None, 0.02, 0.04],
        'test_strengths': [None, *STRENGTHS], 'held_out_test_strength': 0.06,
        'fmb_scoring': '15 published class IDs including background; 14-foreground also reported',
        'nuc_scope': 'Synthetic injected offsets on INFRARED100 release frames; DLS/FLIR no independent reference.',
        'limits': ['Numeric validation blocks are a grouping proxy; capture-session metadata not verified.',
                   'Clear/observed denotes the released source without new injected offsets.',
                   'Real detector calibration and same-scene clean references are unavailable.',
                   'One training seed and same-backbone internal controls; external pretrained comparisons pending.'],
    })


def run_job(run, stage, name, arguments):
    result = run / stage / f'{name}.json'
    if result.exists():
        print(f'{stage} reused completed output {result.name}', flush=True)
        return result
    result.parent.mkdir(parents=True, exist_ok=True)
    job_log = run / 'logs' / f'{stage}-{name}.log'
    job_log.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, '-X', 'utf8', '-B', '-u', *map(str, arguments), '--output', str(result)]
    save(run / 'status.json', {'state': 'running', 'stage': stage, 'job': name,
                               'console_log': str(job_log), 'run_dir': str(run), 'command': argv})
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')
    with job_log.open('ab') as log:
        log.write(('\n' + subprocess.list2cmdline(argv) + '\n').encode())
        log.flush()
        subprocess.run(argv, cwd=run / 'source', stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    if not result.is_file():
        raise ValueError(f'Job did not produce a result: {result}')
    print(f'{stage} completed {result.name}', flush=True)
    return result


def weights(run, dataset, variant):
    return run / 'weights' / f'{dataset}-{variant}.pt'


def train(run, config):
    selected = {}
    for dataset in SEGMENTATION:
        for name, (variant, center, margin, extra) in config['models'].items():
            key = f'{dataset}-{name}'
            result = run_job(run, 'training', key, [
                '-m', 'passive_thermal.run', 'train-seg', run / 'manifests' / f'{dataset}.json',
                '--variant', variant, '--center', center, '--margin-weight', margin,
                '--seed', config['seed'], '--epochs', config['epochs'], '--learning-rate', config['learning_rate'],
                '--device', config['device'], '--progress-every', '25', '--checkpoint', weights(run, dataset, name),
                '--resume-state', run / 'weights' / 'recovery' / f'{key}.pt',
                *extra,
            ])
            selected[key] = {'file': str(weights(run, dataset, name)), **load(result)}
    save(run / 'selected.json', selected)


def evaluate(run, config):
    selected = load(run / 'selected.json')
    results = {}
    for dataset in SEGMENTATION:
        for name in config['models']:
            key = f'{dataset}-{name}'
            if key not in selected or not weights(run, dataset, name).is_file():
                raise ValueError('Missing validation-selected weight')
            result = run_job(run, 'results', key, [
                '-m', 'passive_thermal.run', 'eval-seg', run / 'manifests' / f'{dataset}.json', '--split', 'test',
                '--device', config['device'], '--progress-every', '50', '--checkpoint', weights(run, dataset, name),
            ])
            results[key] = {group: data for group, data in load(result).items()
                            if group == 'all' or group.startswith('condition:')}
    correction = {}
    for dataset in CORRECTION:
        for center in config['correction_centers']:
            key = f'{dataset}-{center}'
            result = run_job(run, 'results', key, [
                '-m', 'passive_thermal.run', 'nuc', run / 'manifests' / f'{dataset}.json', '--split', 'test',
                '--center', center, '--device', config['device'], '--progress-every', '50',
            ])
            correction[key] = load(result)['summary']
    save(run / 'summary.json', {'segmentation': results, 'correction': correction, 'limits': config['limits']})
    save(run / 'status.json', {'state': 'complete', 'run_dir': str(run), 'summary': str(run / 'summary.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'verify', 'train', 'evaluate'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage == 'prepare':
        prepare(args.data.resolve(strict=True), run)
        return
    try:
        if args.stage == 'verify':
            run_job(run, 'verification', 'entrypoints', ['-m', 'passive_thermal.verify_engine'])
        elif args.stage == 'train':
            train(run, load(run / 'config.json'))
        else:
            evaluate(run, load(run / 'config.json'))
    except BaseException:
        status = load(run / 'status.json') if (run / 'status.json').exists() else {}
        save(run / 'status.json', {**status, 'state': 'failed'})
        raise


if __name__ == '__main__':
    main()
