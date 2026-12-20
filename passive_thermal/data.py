"""Explicit thermal inputs, label dictionaries and source-disjoint evaluation manifests."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


SPLITS = ('train', 'val', 'test')
ENCODINGS = ('mfnet_rgbt8', 'thermal8', 'thermal_raw')


def read_frame(path, encoding, full_scale):
    if path.suffix.lower() == '.npy':
        values = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            if image.mode in ('P', '1'):
                raise ValueError(f'Thermal imagery must contain explicit sample values: {path}')
            values = np.array(image)
    if encoding == 'mfnet_rgbt8':
        if values.ndim != 3 or values.shape[-1] != 4 or values.dtype != np.uint8:
            raise ValueError(f'Expected four-channel MFNet RGB-T image: {path}')
        values = values[..., 3]
    if values.ndim != 2 or min(values.shape) < 2 or values.dtype.kind not in ('i', 'u', 'f'):
        raise ValueError(f'Expected an H×W thermal image: {path}')
    if encoding == 'thermal8' and values.dtype != np.uint8:
        raise ValueError(f'Expected uint8 intensity: {path}')
    values = values.astype(np.float64)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > full_scale:
        raise ValueError(f'Sample values fall outside the declared scale: {path}')
    return torch.from_numpy(values / full_scale).unsqueeze(0)


def read_label(path, palette, classes, ignore_index, index_map=None):
    with Image.open(path) as image:
        raw = np.array(image)
        if raw.ndim == 3:
            if not palette:
                raise ValueError(f'Color label requires an explicit color dictionary: {path}')
            raw = np.array(image.convert('RGB'))
    if raw.ndim == 3:
        values = np.full(raw.shape[:2], np.iinfo(np.int64).min, dtype=np.int64)
        for color, index in palette.items():
            rgb = tuple(bytes.fromhex(color.removeprefix('#')))
            if len(rgb) != 3:
                raise ValueError(f'Invalid label color: {color}')
            values[(raw == rgb).all(-1)] = int(index)
    else:
        values = raw.astype(np.int64)
        if index_map is not None:
            if values.min() < 0 or values.max() >= len(index_map):
                raise ValueError(f'Unexpected source label value in {path}')
            values = index_map[values]
    if (values == np.iinfo(np.int64).min).any() or ((values != ignore_index) & ((values < 0) | (values >= classes))).any():
        raise ValueError(f'Unexpected label value or color in {path}')
    return torch.from_numpy(values)


def known_offsets(height, width, strength, template):
    seed = int.from_bytes(hashlib.sha256(template.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    amplitude = math.sqrt(3) * strength
    profiles = []
    bounds = []
    for count in (height, width):
        uncentered = rng.uniform(-amplitude, amplitude, count)
        profiles.append(torch.from_numpy(uncentered - uncentered.mean()))
        bounds.append(torch.full((count,), 2 * amplitude * (count - 1) / count, dtype=torch.float64))
    return profiles, bounds


def read_calibration(path, record, height, width):
    value = json.loads(path.read_text(encoding='utf-8'))
    for key in ('sensor', 'session', 'full_scale'):
        if value.get(key) != record.get(key):
            raise ValueError(f'Calibration and sample disagree on {key}: {path}')
    if not value.get('reference_id') or value.get('coordinate_system') != 'native' or value.get('model') != 'centered_additive':
        raise ValueError(f'Missing calibration reference or incorrect detector model: {path}')
    result = []
    for axis, size in (('row', height), ('column', width)):
        center = torch.tensor(value[f'{axis}_center'], dtype=torch.float64)
        radius = torch.tensor(value[f'{axis}_radius'], dtype=torch.float64)
        if (center.shape != (size,) or radius.shape != center.shape or not torch.isfinite(center).all()
                or not torch.isfinite(radius).all() or (radius < 0).any() or abs(center.sum().item()) > 1e-10):
            raise ValueError(f'Invalid centered {axis} calibration: {path}')
        result.append((center - center.mean(), radius))
    return result


class Manifest:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding='utf-8'))
        self.path = path
        self.root = path.parent
        self.classes = int(data.get('num_classes', 0))
        self.ignore_index = int(data.get('ignore_index', 255))
        self.palette = data.get('palette', {})
        self.report_without_background = data.get('report_without_background', False)
        self.index_map = (np.asarray(data['index_map'], dtype=np.int64)
                          if 'index_map' in data else None)
        if self.classes < 0 or 0 <= self.ignore_index < self.classes:
            raise ValueError('ignore_index cannot be an evaluated class')
        self.records = data['records']
        owners = {}
        ids = set()
        fingerprints = {}
        def claim(key, split):
            if owners.setdefault(key, split) != split:
                raise ValueError(f'Cross-split source, file, or template overlap: {key[1]}')
        for item in self.records:
            split = item['split']
            if split not in SPLITS or not item['source_id'] or not item['id'] or item['id'] in ids:
                raise ValueError(f'Invalid record split, source or duplicate id: {item}')
            ids.add(item['id'])
            claim(('source', item['source_id']), split)
            encoding, mode = item['encoding'], item['mode']
            if encoding not in ENCODINGS or mode not in ('synthetic', 'stress', 'observed') or not item.get('session'):
                raise ValueError(f'Explicit encoding, mode and acquisition session required: {item["id"]}')
            scale = float(item.get('full_scale', 0))
            if not math.isfinite(scale) or scale <= 0 or (encoding != 'thermal_raw' and scale != 255):
                raise ValueError(f'Invalid fixed sample scale: {item["id"]}')
            if mode in ('synthetic', 'stress'):
                if not item.get('template') or not math.isfinite(item['strength']) or item['strength'] <= 0 or 'calibration' in item:
                    raise ValueError(f'Invalid synthetic degradation: {item["id"]}')
                claim(('template', item['template']), split)
            if 'calibration' in item:
                if (encoding != 'thermal_raw' or item.get('coordinate_system') != 'native'
                        or item.get('operating_model') != 'centered_additive' or not item.get('sensor')):
                    raise ValueError(f'Measured bounds require native linear raw and an explicit detector model: {item["id"]}')
            for key in ('image', 'clean', 'label'):
                if key in item:
                    file_path = (self.root / item[key]).resolve(strict=True)
                    claim(('path', file_path), split)
                    if key == 'image':
                        if file_path not in fingerprints:
                            fingerprints[file_path] = hashlib.sha256(file_path.read_bytes()).digest()
                        claim(('content', fingerprints[file_path]), split)

    def dataset(self, split, task):
        return ThermalDataset(self, split, task)


class ThermalDataset(Dataset):
    def __init__(self, manifest, split, task):
        self.manifest = manifest
        self.rows = [item for item in manifest.records if item['split'] == split]
        if not self.rows:
            raise ValueError(f'Empty explicit split: {split}')
        self.task = task

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        item = self.rows[index]
        root = self.manifest.root
        image = read_frame(root / item['image'], item['encoding'], float(item['full_scale']))
        height, width = image.shape[-2:]
        rows = torch.zeros(height, dtype=torch.float64)
        columns = torch.zeros(width, dtype=torch.float64)
        radii = rows.clone(), columns.clone()
        result = {'id': item['id'], 'session': item['session'], 'stratum': item.get('stratum', 'unmarked'),
                  'condition': item.get('condition', item['mode'])}
        if 'strength' in item:
            result['strength'] = item['strength']
        kind = 'unavailable'
        if item['mode'] in ('synthetic', 'stress'):
            (delta_rows, delta_columns), radii = known_offsets(height, width, item['strength'], item['template'])
            result['clean'] = image
            if item['mode'] == 'stress':
                image = image * (1 + delta_columns[None, None, :]) + delta_rows[None, :, None]
                kind = 'stress_uncovered'
            else:
                image = image + delta_rows[None, :, None] + delta_columns[None, None, :]
                kind = 'synthetic'
        elif 'calibration' in item:
            (rows, row_radius), (columns, column_radius) = read_calibration(root / item['calibration'], item, height, width)
            radii = row_radius, column_radius
            kind = 'measured'
        if item.get('clean') and self.task == 'nuc':
            if item['mode'] != 'observed':
                raise ValueError('Synthetic row takes its clean reference from image')
            result['clean'] = read_frame(root / item['clean'], item['encoding'], float(item['full_scale']))
            if result['clean'].shape != image.shape:
                raise ValueError(f'Unmatched restoration grids: {item["id"]}')
        if self.task == 'seg':
            if self.manifest.classes < 2:
                raise ValueError('Segmentation requires num_classes >= 2')
            target = read_label(root / item['label'], self.manifest.palette, self.manifest.classes,
                                self.manifest.ignore_index, self.manifest.index_map)
            if target.shape != (height, width):
                raise ValueError(f'Unmatched semantic label grid: {item["id"]}')
            result['label'] = target
        result.update(image=image, row_center=rows, column_center=columns,
                      row_radius=radii[0], column_radius=radii[1], supported=kind in ('synthetic', 'measured'), kind=kind)
        return result
