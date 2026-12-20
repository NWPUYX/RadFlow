"""Thermal SegFormer-B0 with optional native-grid RadFlow affine logits."""

import torch
from torch import nn
from torch.nn import functional as F

from .engine import lower_margin


WIDTHS = (32, 64, 160, 256)


def tokens(image):
    return image.flatten(2).transpose(1, 2)


def spatial(sequence, height, width):
    return sequence.transpose(1, 2).reshape(sequence.shape[0], -1, height, width)


class MixBlock(nn.Module):
    def __init__(self, width, heads, reduction, drop_path):
        super().__init__()
        self.heads = heads
        self.drop_path = drop_path
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        if reduction > 1:
            self.reduce = nn.Conv2d(width, width, reduction, stride=reduction)
            self.reduce_norm = nn.LayerNorm(width, eps=1e-6)
        else:
            self.reduce = None
        self.attention_projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.expand = nn.Linear(width, width * 4)
        self.depthwise = nn.Conv2d(width * 4, width * 4, 3, padding=1, groups=width * 4)
        self.contract = nn.Linear(width * 4, width)

    def residual(self, shortcut, branch):
        if self.training and self.drop_path:
            keep = 1 - self.drop_path
            mask = torch.rand((branch.shape[0], 1, 1), device=branch.device) < keep
            branch = branch * mask / keep
        return shortcut + branch

    def forward(self, sequence, height, width):
        x = self.norm1(sequence)
        source = self.reduce_norm(tokens(self.reduce(spatial(x, height, width)))) if self.reduce else x
        q, k, v = (layer(value).unflatten(-1, (self.heads, -1)).transpose(1, 2).contiguous()
                   for layer, value in ((self.query, x), (self.key, source), (self.value, source)))
        mixed = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2)
        sequence = self.residual(sequence, self.attention_projection(mixed))
        features = self.depthwise(spatial(self.expand(self.norm2(sequence)), height, width))
        return self.residual(sequence, self.contract(F.gelu(tokens(features))))


class MiTStage(nn.Module):
    def __init__(self, index, incoming, width, heads, reduction):
        super().__init__()
        kernel, stride = (7, 4) if index == 0 else (3, 2)
        self.patch = nn.Conv2d(incoming, width, kernel, stride=stride, padding=kernel // 2)
        self.patch_norm = nn.LayerNorm(width, eps=1e-6)
        self.blocks = nn.ModuleList(MixBlock(width, heads, reduction, 0.1 * (2 * index + block) / 7)
                                    for block in range(2))
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, image):
        patches = self.patch(image)
        height, width = patches.shape[-2:]
        sequence = self.patch_norm(tokens(patches))
        for block in self.blocks:
            sequence = block(sequence, height, width)
        return spatial(self.norm(sequence), height, width)


class ThermalSegFormer(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        self.classes = classes
        self.variant = variant
        self.stages = nn.ModuleList(
            MiTStage(index, incoming, width, heads, reduction)
            for index, (incoming, width, heads, reduction) in enumerate(
                zip((1, *WIDTHS[:-1]), WIDTHS, (1, 2, 5, 8), (8, 4, 2, 1), strict=True))
        )
        self.projections = nn.ModuleList(nn.Conv2d(width, 256, 1) for width in WIDTHS)
        self.fuse = nn.Sequential(nn.Conv2d(1024, 256, 1, bias=False), nn.BatchNorm2d(256),
                                  nn.ReLU(), nn.Dropout2d(0.1))
        head = nn.Conv2d(256, classes, 1)
        nn.init.xavier_uniform_(head.weight)
        nn.init.zeros_(head.bias)
        if variant == 'axial':
            self.head = nn.Conv2d(256, classes * 3, 1)
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.bias.zero_()
                self.head.weight[::3].copy_(head.weight)
        else:
            self.head = head

    def load_imagenet_encoder(self, path):
        upstream = torch.load(path, map_location='cpu', weights_only=True)
        copied = set()
        for index, stage in enumerate(self.stages):
            pairs = {'patch': f'patch_embeddings.{index}.proj', 'patch_norm': f'patch_embeddings.{index}.layer_norm',
                     'norm': f'layer_norm.{index}'}
            for block_index, block in enumerate(stage.blocks):
                prefix = f'block.{index}.{block_index}'
                names = {'norm1': 'layer_norm_1', 'norm2': 'layer_norm_2', 'query': 'attention.self.query',
                         'key': 'attention.self.key', 'value': 'attention.self.value',
                         'attention_projection': 'attention.output.dense', 'expand': 'mlp.dense1',
                         'depthwise': 'mlp.dwconv.dwconv', 'contract': 'mlp.dense2'}
                if block.reduce is not None:
                    names.update(reduce='attention.self.sr', reduce_norm='attention.self.layer_norm')
                pairs.update({f'blocks.{block_index}.{local}': f'{prefix}.{remote}' for local, remote in names.items()})
            state = {}
            for local in stage.state_dict():
                module, parameter = local.rsplit('.', 1)
                key = f'segformer.encoder.{pairs[module]}.{parameter}'
                tensor = upstream[key]
                if index == 0 and local == 'patch.weight':
                    tensor = tensor.sum(dim=1, keepdim=True)
                state[local] = tensor
                copied.add(key)
            stage.load_state_dict(state, strict=True)
        if copied != {key for key in upstream if key.startswith('segformer.encoder.')}:
            raise ValueError('Incomplete NVIDIA MiT encoder mapping')
        return len(copied)

    def coefficients(self, image):
        features = []
        source = (image.float() - 0.5) / 0.25
        for stage in self.stages:
            source = stage(source)
            features.append(source)
        size = features[0].shape[-2:]
        outputs = [F.interpolate(projection(item), size=size, mode='bilinear', align_corners=False)
                   for projection, item in zip(self.projections, features, strict=True)]
        params = self.head(self.fuse(torch.cat(outputs[::-1], dim=1))).float()
        return F.interpolate(params, size=image.shape[-2:], mode='bilinear', align_corners=False)

    def predictions(self, params, observation, certifying=False):
        slopes = None
        if self.variant == 'axial':
            params = params.unflatten(1, (self.classes, 3))
            slopes = params[:, :, 1:]
            nominal = params[:, :, 0] + (slopes * observation['profiles'].to(params.dtype).unsqueeze(1)).sum(2)
            bound_logits = nominal + (slopes * observation['shift'].to(params.dtype).unsqueeze(1)).sum(2)
        else:
            nominal = bound_logits = params
        label = nominal.argmax(1, keepdim=True)
        margin = torch.full_like(nominal[:, :1], torch.nan)
        if certifying and slopes is not None:
            margin = lower_margin(bound_logits, slopes, observation['radius'].to(params.dtype), label)
            margin = torch.where(observation['supported'], margin, torch.nan)
        return {'logits': nominal, 'bound_logits': bound_logits, 'slopes': slopes, 'label': label,
                'margin': margin, 'stable': margin > 0}
