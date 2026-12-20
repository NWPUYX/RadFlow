"""Common thermal segmentation input, training and scoring."""

import argparse
import ast
from collections import defaultdict
from functools import partial
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .comparison_restoration import ROOT, RF06
from .comparison_runtime import batches, fit, prediction_batch, precision
from .data import Manifest, known_offsets
from .engine import observe
from .metrics import SegmentationMetrics, boundaries
from .segformer import ThermalSegFormer
from .segformer_study import BINS, coverage_counts, matched_coverage
from .study import load, save


class VitBlock(nn.Module):
    def __init__(self, width, heads, scale, epsilon):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, eps=epsilon)
        self.norm2 = nn.LayerNorm(width, eps=epsilon)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)
        if scale:
            self.scale1 = nn.Parameter(torch.ones(width))
            self.scale2 = nn.Parameter(torch.ones(width))
        else:
            self.scale1 = self.scale2 = 1.

    def forward(self, value):
        batch, tokens, width = value.shape
        q, k, v = self.qkv(self.norm1(value)).reshape(batch, tokens, 3, self.heads, width // self.heads).permute(
            2, 0, 3, 1, 4).unbind()
        branch = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, tokens, width)
        value = value + self.scale1 * self.proj(branch)
        return value + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(value))))


class ViT(nn.Module):
    def __init__(self, width, heads, patch, grid, scale, final_norm):
        super().__init__()
        self.patch = patch
        self.grid = grid
        self.embed = nn.Conv2d(3, width, patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(1, grid * grid + 1, width))
        self.blocks = nn.ModuleList(VitBlock(width, heads, scale, 1e-6) for _ in range(12))
        self.norm = nn.LayerNorm(width, eps=1e-6) if final_norm else nn.Identity()

    def forward(self, image):
        y, x = image.shape[-2:]
        image = F.pad(image, (0, (-x) % self.patch, 0, (-y) % self.patch), mode="replicate")
        mean = image.new_tensor((.485, .456, .406))[None, :, None, None]
        deviation = image.new_tensor((.229, .224, .225))[None, :, None, None]
        image = (image - mean) / deviation
        values = self.embed(image)
        height, width = values.shape[-2:]
        position = self.position[:, 1:].transpose(1, 2).reshape(1, -1, self.grid, self.grid)
        position = F.interpolate(position.float(), size=(height, width), mode="bicubic", align_corners=False)
        patch = values.flatten(2).transpose(1, 2) + position.flatten(2).transpose(1, 2).to(values.dtype)
        token = (self.cls_token + self.position[:, :1]).expand(len(patch), -1, -1).to(patch.dtype)
        value = torch.cat((token, patch), dim=1)
        for block in self.blocks:
            value = block(value)
        return self.norm(value[:, 1:]).transpose(1, 2).reshape(len(patch), -1, height, width)


def convolution(source, target, size):
    return nn.Sequential(nn.Conv2d(source, target, size, padding=size // 2, bias=False),
                         nn.BatchNorm2d(target), nn.ReLU(inplace=True))


class UPer(nn.Module):
    def __init__(self, channels, width, classes):
        super().__init__()
        self.pool = nn.ModuleList(nn.Sequential(nn.AdaptiveAvgPool2d(scale), convolution(channels[-1], width, 1))
                                  for scale in (1, 2, 3, 6))
        self.deep = convolution(channels[-1] + 4 * width, width, 3)
        self.lateral = nn.ModuleList(convolution(count, width, 1) for count in channels[:-1])
        self.refine = nn.ModuleList(convolution(width, width, 3) for _ in channels[:-1])
        self.merge = convolution(4 * width, width, 3)
        self.head = nn.Sequential(nn.Dropout2d(.1), nn.Conv2d(width, classes, 1))

    @staticmethod
    def resize(value, reference):
        return F.interpolate(value, reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, features):
        last = features[-1]
        lateral = [layer(value) for layer, value in zip(self.lateral, features[:-1], strict=True)]
        lateral.append(self.deep(torch.cat([last, *(self.resize(layer(last), last) for layer in self.pool)], 1)))
        for i in (2, 1, 0):
            lateral[i] = lateral[i] + self.resize(lateral[i + 1], lateral[i])
        outputs = [layer(value) for layer, value in zip(self.refine, lateral[:-1], strict=True)] + lateral[-1:]
        return self.head(self.merge(torch.cat([self.resize(value, outputs[0]) for value in outputs], 1)))


class UNIPSeg(nn.Module):
    def __init__(self, assets, classes):
        super().__init__()
        self.backbone = ViT(384, 6, 16, 14, False, False)
        with torch.serialization.safe_globals([argparse.Namespace]):
            source = torch.load(assets / "unip-s.pth", map_location="cpu", weights_only=True)["model"]
        state = {}
        for key in self.backbone.state_dict():
            old = {"position": "pos_embed"}.get(key, key.replace("embed.", "patch_embed.proj.", 1)
                                               if key.startswith("embed.") else key)
            for part, selected in (("qkv", "attn.qkv"), ("proj", "attn.proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                if old.startswith("blocks."):
                    old = old.replace(f".{part}.", f".{selected}.")
            state[key] = source[old]
        self.backbone.load_state_dict(state, strict=True)
        self.scales = nn.ModuleList((nn.Sequential(nn.ConvTranspose2d(384,384,2,2), nn.BatchNorm2d(384),
                                                  nn.GELU(), nn.ConvTranspose2d(384,384,2,2)),
                                    nn.ConvTranspose2d(384,384,2,2), nn.Identity(), nn.MaxPool2d(2,2)))
        self.decoder = UPer((384,384,384,384), 384, classes)

    def forward(self, image):
        value = self.backbone(image)
        logits = self.decoder([scale(value) for scale in self.scales])
        return F.interpolate(logits, image.shape[-2:], mode="bilinear", align_corners=False)


class AnyThermalSeg(nn.Module):
    def __init__(self, assets, classes, *, official=False):
        super().__init__()
        self.backbone = ViT(768,12,14,37,True,True)
        history = torch.load(assets / "any-mfnet.bin", map_location="cpu", weights_only=True)
        state = {"embed.weight": history["backbone.embeddings.patch_embeddings.projection.weight"],
                 "embed.bias": history["backbone.embeddings.patch_embeddings.projection.bias"],
                 "cls_token": history["backbone.embeddings.cls_token"], "position": history["backbone.embeddings.position_embeddings"]}
        for name in ("weight", "bias"):
            state[f"norm.{name}"] = history[f"backbone.layernorm.{name}"]
        for layer in range(12):
            prefix = f"backbone.encoder.layer.{layer}."
            target = f"blocks.{layer}."
            for local, original in (("norm1", "norm1"), ("norm2", "norm2"), ("proj", "attention.output.dense"),
                                    ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                for name in ("weight", "bias"):
                    state[target + local + "." + name] = history[prefix + original + "." + name]
            for name in ("weight", "bias"):
                state[target + f"qkv.{name}"] = torch.cat([history[prefix + f"attention.attention.{k}.{name}"]
                                                           for k in ("query", "key", "value")], dim=0)
            for n in (1, 2):
                state[target + f"scale{n}"] = history[prefix + f"layer_scale{n}.lambda1"]
        self.backbone.load_state_dict(state, strict=True)
        self.backbone.requires_grad_(False)
        width = history["head.0.weight"].shape[0]
        kernel = history["head.0.weight"].shape[-1]
        self.head = nn.Sequential(nn.Conv2d(768,width,kernel,padding=kernel//2), nn.ReLU(), nn.Dropout2d(.1),
                                  nn.Conv2d(width,classes,1))
        if official:
            source = {key.removeprefix("head."): value for key, value in history.items() if key.startswith("head.")}
            self.head.load_state_dict(source, strict=True)

    def forward(self, image):
        with torch.no_grad():
            value = self.backbone(image)
        return F.interpolate(self.head(value), image.shape[-2:], mode="bilinear", align_corners=False)


class LocalSegFormer(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        self.net = ThermalSegFormer(classes, variant)
        self.net.load_imagenet_encoder(RF06 / "initial/mit-b0.pth")
        self.variant = variant

    def forward(self, image):
        if self.variant == "raw":
            return self.net.coefficients(image)
        n, _, height, width = image.shape
        rows = image.new_zeros((n,height), dtype=torch.float64)
        cols = image.new_zeros((n,width), dtype=torch.float64)
        sample = dict(image=image,row_center=rows,column_center=cols,row_radius=rows,column_radius=cols,
                      supported=torch.zeros(n,device=image.device,dtype=torch.bool))
        observation = observe(sample, "calibrated")
        return self.net.predictions(self.net.coefficients(observation["invariant"]), observation)["logits"]


def make_segmentation(name, assets, classes):
    if name == "segformer_b0":
        return LocalSegFormer(classes, "raw")
    if name == "radflow_rf06":
        return LocalSegFormer(classes, "axial")
    if name == "unip_s":
        return UNIPSeg(assets, classes)
    if name.startswith("anythermal"):
        return AnyThermalSeg(assets, classes, official=name == "anythermal_official")
    if name == "tinn":
        from .comparison_tinn import TINNSeg

        return TINNSeg(assets, classes)
    raise ValueError(f"Unknown segmentation model {name}")


def split_manifest(dataset, split):
    if dataset == "fmb":
        path = ROOT / "runs/RF03-20261206/manifests/fmb.json"
    else:
        path = RF06 / "manifests" / f"{dataset}-{'test' if split == 'test' else 'fit'}.json"
    return Manifest(path)


def rows_for(dataset, split):
    manifest = split_manifest(dataset, split)
    native = manifest.dataset(split, "seg")
    if dataset == "fmb" and split == "train":
        selected = {}
        for index, row in enumerate(native.rows):
            selected.setdefault(row["source_id"],index)
        rows = [native[index] for index in selected.values()]
        for row in rows:
            if "clean" in row:
                row["image"] = row["clean"]
        return manifest,rows
    indices = [index for index, row in enumerate(native.rows) if row.get("condition") == "observed"]
    if not indices:
        raise ValueError(f"No unique observed files for {dataset}/{split}")
    return manifest, [native[index] for index in indices]


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row["image"].shape)].append(row)
    return groups


@torch.inference_mode()
def segmentation_scores(model, rows, classes, out, conditions, *, selecting=False, preprocessor=None):
    model.eval()
    results = {}
    forward = model if preprocessor is None else lambda image: model(preprocessor(image))
    shapes = grouped(rows)
    sizes = {}
    for shape, group in shapes.items():
        sample = group[0]["image"][None].to(device="cuda",dtype=torch.float32)
        cache = out / (("validation-" if selecting else "inference-") + "x".join(map(str, shape)) + ".json")
        if selecting and cache.is_file():
            sizes[shape] = load(cache)["selected"]
        else:
            def wrapped(value):
                with precision():
                    return forward(value)
            sizes[shape] = prediction_batch(wrapped, sample, min(len(group), 64), cache)
    for condition in conditions:
        metrics = SegmentationMetrics(classes)
        hist = np.zeros((4, BINS), dtype=np.int64)
        truth_edges = 0
        edge_counts = np.zeros(4, dtype=np.int64)
        for shape, group in shapes.items():
            for part in batches(len(group), sizes[shape]):
                current = group[part]
                images = torch.stack([row["image"] for row in current])
                if condition != "observed":
                    for i, row in enumerate(current):
                        r, c = known_offsets(*images.shape[-2:], float(condition), f'paper-comparison:{row["id"]}')[0]
                        images[i] += (r[..., None] + c[None, ...]).to(images.dtype)
                with precision():
                    logits = forward(images.to(device="cuda",dtype=torch.float32)).float().cpu()
                labels = logits.argmax(dim=1, keepdim=True)
                for index, row in enumerate(current):
                    target = row["label"][None]
                    predicted = labels[index:index+1]
                    result = dict(label=predicted, logits=logits[index:index+1], stable=torch.zeros_like(predicted,dtype=torch.bool),
                                  slopes=None, margin=None)
                    metrics.add(result,target,255,False,selection=selecting)
                    if not selecting:
                        counts, edges = coverage_counts(result,target,255,False)
                        hist += counts
                        truth_edges += edges
                        valid = target[0] != 255
                        truth_edge = boundaries(target[0],valid)
                        predicted_edge = boundaries(predicted[0,0],valid)
                        neighborhood = lambda edge: F.max_pool2d(edge[None,None].float(), 5, 1, 2)[0,0].bool()
                        edge_counts += (int((predicted_edge & neighborhood(truth_edge)).sum()), int(predicted_edge.sum()),
                                        int((truth_edge & neighborhood(predicted_edge)).sum()), int(truth_edge.sum()))
        result = metrics.result()
        if not selecting:
            precision_edge, recall_edge = edge_counts[0]/max(1,edge_counts[1]),edge_counts[2]/max(1,edge_counts[3])
            result["boundary_f1_tolerance_2"] = 2*precision_edge*recall_edge / max(1e-12,precision_edge+recall_edge)
            result["matched_coverage"] = matched_coverage(hist, truth_edges)
            result["confusion"] = metrics.confusion.tolist()
            result["frames"] = len(rows)
            result["image_ids"] = sorted(row["id"] for row in rows)
        results[condition] = result
        print(f"segmentation {out.name}/{condition}: {len(rows)} frames mIoU={result['miou']}", flush=True)
    return results


def fit_segmentation(model, dataset, out, config):
    manifest, training = rows_for(dataset, "train")
    _, validation = rows_for(dataset, "val")
    crop = config["patch"]

    def draw(step, effective):
        rng = np.random.default_rng(config["seed"] * 100003 + step)
        images, labels = [], []
        for index in rng.integers(len(training), size=effective):
            row = training[index]
            image, label = row["image"], row["label"]
            dy, dx = (max(0,crop-value) for value in image.shape[-2:])
            if dy or dx:
                image = F.pad(image,(0,dx,0,dy),mode="replicate")
                label = F.pad(label,(0,dx,0,dy),value=255)
            y, x = (int(rng.integers(value-crop+1)) for value in image.shape[-2:])
            image, label = image[..., y:y+crop,x:x+crop], label[y:y+crop,x:x+crop]
            if rng.random() < .5:
                image, label = image.flip(-1), label.flip(-1)
            images.append(image)
            labels.append(label)
        return torch.stack(images).to(device="cuda",dtype=torch.float32), torch.stack(labels).cuda()

    def metric(current):
        return segmentation_scores(current,validation,manifest.classes,out,("observed",),selecting=True)["observed"]["miou"]

    x, y = draw(1, 1)
    def objective(logits, label):
        nonzero = (label != 255).sum(dim=(-2,-1)).clamp_min(1)
        values = F.cross_entropy(logits,label,ignore_index=255,reduction="none").sum(dim=(-2,-1))
        return (values / nonzero).mean()

    return fit(model, out, config, (x, y), draw, metric, objective)
