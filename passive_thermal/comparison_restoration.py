"""Native-grid restoration models and the common ASCNet evaluation."""

from io import BytesIO
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .author_training import samples
from .column_correction import digest, load_development, offset_median, perturb, window
from .column_mean_study import radiometric_components
from .comparison_runtime import batches, fit, prediction_batch
from .gain_eval import reference_masks
from .gain_study import frozen_bias, statistics
from .native_detail_study import example, frozen, summarize
from .public_destripe import author_ascnet, generate_author_default, load_input_manifest, read_image, scores
from .study import load, save


ROOT = Path(__file__).resolve().parents[1]
RF06 = ROOT / "runs/RF06-public-20261206"
RF19 = ROOT / "runs/RF19-joint-affine-20261207"
AUDIT = ROOT / "runs/RF15-native-column-20261207/author_training_audit.json"


def author_code(path, member=None):
    if member is None:
        payload, label = path.read_bytes(), str(path)
    else:
        with ZipFile(path) as archive:
            matches = [name for name in archive.namelist() if name.endswith(member)]
            if len(matches) != 1:
                raise ValueError(f"Author source selection is ambiguous: {member}")
            label = matches[0]
            payload = archive.read(label)
    namespace = {"__name__": "reviewed_author_model"}
    exec(compile(payload, label, "exec"), namespace)
    return namespace


class WaveletSNR(nn.Module):
    """Apply the author's SNRWDNN with the 2D Haar packing in its test script."""

    def __init__(self, assets):
        super().__init__()
        self.network = author_code(assets / "snrwdnn.zip", "/torch_version/snrwdnn_model.py")["SNRWDNN"](4)

    @staticmethod
    def split(value):
        even, odd = value[..., ::2], value[..., 1::2]
        return (even + odd) * math.sqrt(.5), (even - odd) * math.sqrt(.5)

    @staticmethod
    def merge(a, b):
        even, odd = (a + b) * math.sqrt(.5), (a - b) * math.sqrt(.5)
        return torch.stack((even, odd), dim=-1).flatten(-2, -1)

    def forward(self, image):
        low, high = self.split(image.transpose(-1, -2))
        ll, lv = self.split(low.transpose(-1, -2))
        lh, hh = self.split(high.transpose(-1, -2))
        bands = self.network(torch.cat((ll, lh, lv, hh), dim=1))
        ll, lh, lv, hh = bands.split(1, dim=1)
        return self.merge(self.merge(ll, lv).transpose(-1, -2),
                          self.merge(lh, hh).transpose(-1, -2)).transpose(-1, -2)


class DLSNUC(nn.Module):
    """PyTorch implementation of the released Matlab demo's model1, case 4."""

    def __init__(self, assets):
        super().__init__()
        from scipy.io import loadmat

        with ZipFile(assets / "dls.zip") as archive:
            data = archive.read("DLS-NUC-master/desCNN_Models/model1.mat")
        original = loadmat(BytesIO(data), simplify_cells=True)["model"]
        layers = []
        for index, (kernel, bias) in enumerate(zip(original["weight"], original["bias"], strict=True)):
            kernel, bias = np.asarray(kernel), np.asarray(bias).reshape(-1)
            if index == 0:
                kernel = kernel[:, :, None, :]
            if index == 10:
                kernel = kernel[:, :, :, None]
            if index == 9:
                module = nn.ConvTranspose2d(kernel.shape[3], kernel.shape[2], kernel.shape[:2], stride=3)
            else:
                module = nn.Conv2d(kernel.shape[2], kernel.shape[3], kernel.shape[:2], padding=kernel.shape[0]//2)
            with torch.no_grad():
                module.weight.copy_(torch.from_numpy(kernel.transpose(3, 2, 0, 1).copy()))
                module.bias.copy_(torch.as_tensor(bias.copy()))
            layers.append(module)
        self.layers = nn.ModuleList(layers)

    def forward(self, image):
        height, width = image.shape[-2:]
        padded = F.pad(image, (0, (-width) % 3, 0, (-height) % 3), mode="replicate")
        fine = self.layers[0](padded)
        value = F.max_pool2d(fine, 3, 3)
        for layer in self.layers[1:8]:
            value = layer(value).relu()
        value = self.layers[9](self.layers[8](value))
        return (padded - self.layers[10](torch.cat((fine, value), dim=1)))[..., :height, :width]


class MIRE(nn.Module):
    """Column-rank Gaussian midway equalization with the IPOL TV criterion."""

    def forward(self, image):
        _, ranks = image.sort(dim=-2, stable=True)
        ordered = image.gather(-2, ranks)
        best = image
        best_tv = self.variation(image)
        for sigma in np.arange(.5, 8.01, .5):
            radius = math.floor(4 * sigma + .5)
            grid = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
            kernel = (-.5 * (grid / sigma).square()).softmax(0)[None, None, None]
            target = F.conv2d(F.pad(ordered, (radius, radius, 0, 0), mode="reflect"), kernel)
            filtered = torch.empty_like(image).scatter_(-2, ranks, target)
            tv = self.variation(filtered)
            accepted = tv < best_tv
            best = torch.where(accepted, filtered, best)
            best_tv = torch.minimum(tv, best_tv)
        return best

    @staticmethod
    def variation(image):
        return image.diff(dim=-1).abs().sum((-2, -1), keepdim=True)


class FloatWaveletModel(nn.Module):
    """The author's custom wavelet backward expects float32 filters and signals."""

    def __init__(self, model):
        super().__init__()
        self.model=model

    def forward(self, image):
        with torch.autocast("cuda",enabled=False):
            return self.model(image.float())


def make_model(name, assets):
    if name == "restormer":
        if str(assets / "vendor") not in sys.path:
            sys.path.insert(0, str(assets / "vendor"))
        return author_code(assets / "restormer.py")["Restormer"](inp_channels=1, out_channels=1)
    if name == "snrwdnn":
        return WaveletSNR(assets)
    if name == "dls_nuc":
        return DLSNUC(assets)
    if name == "mire":
        return MIRE()
    if name == "dinr":
        from .comparison_dinr import DINR

        return DINR()
    if name == "ascnet" or name == "ascnet_matched":
        return FloatWaveletModel(author_ascnet(RF06 / "ascnet", "cpu", pretrained=name == "ascnet"))
    raise ValueError(f"Unknown restoration model {name}")


def development_pairs(clean, seed):
    rng = np.random.RandomState(seed)
    gauss = torch.cat([generate_author_default(frame, rng)[0] for frame in clean.split(1)])
    additive = perturb(clean, "case0", np.random.default_rng(seed))[0]
    return torch.cat((additive, gauss)), clean.repeat(2, 1, 1, 1)


def fit_restoration(model, out, config):
    _, development, _ = frozen_bias(RF19, "cpu")
    source = torch.cat((load_development(development, "train"), samples(AUDIT, 64, 42, "cpu")))
    validation = load_development(development, "validation")
    validation_x, validation_y = (value.cuda() for value in development_pairs(validation, 729109))
    patch = config["patch"]
    size = source.shape[-2:]
    kernel = window("cuda")
    validation_batch = None

    def draw(step, batch):
        generator = np.random.default_rng(config["seed"] * 100003 + step)
        ids = generator.integers(len(source), size=batch)
        rows = generator.integers(size[0] - patch + 1, size=batch)
        columns = generator.integers(size[1] - patch + 1, size=batch)
        clean = torch.stack([source[i, :, y:y + patch, x:x + patch]
                             for i, y, x in zip(ids, rows, columns, strict=True)])
        if step % 2:
            observed = perturb(clean, "case0", generator)[0]
        else:
            rng = np.random.RandomState(config["seed"] * 100003 + step)
            observed = torch.cat([generate_author_default(frame, rng)[0] for frame in clean.split(1)])
        return observed.cuda(), clean.cuda()

    @torch.inference_mode()
    def measure(current):
        nonlocal validation_batch
        current.eval()
        if validation_batch is None:
            validation_batch = prediction_batch(current, validation_x[:1], len(validation_x),
                                                out / "validation_batch.json")
        values = []
        for part in batches(len(validation_x), validation_batch):
            predicted = current(validation_x[part])
            for pred, truth in zip(predicted.split(1),validation_y[part].split(1),strict=True):
                metrics = scores(pred, truth, kernel)
                values.append((100. if metrics["psnr"] is None else metrics["psnr"]) / 40 + metrics["ssim"])
        return np.mean(values)

    x, y = draw(1, 1)
    return fit(model, out, config, (x, y), draw, measure, F.l1_loss)


def official_inputs(device):
    asset = RF06 / "ascnet"
    manifest = load_input_manifest(asset)
    rng = np.random.RandomState(42)
    records = []
    for row in manifest["pairs"]:
        clean = read_image(asset / row["clean"]["path"], "cpu")
        archived = read_image(asset / row["observed"]["path"], "cpu")
        generated, info = generate_author_default(clean, rng)
        records.append((row["id"], clean, archived, generated, info))
    images = {name: torch.cat([row[index] for row in records]).to(device)
              for index, name in ((1, "clean"), (2, "archived"), (3, "generated_script"))}
    return records, images


@torch.inference_mode()
def score_restoration(name, model, out, *, dump_predictions=False):
    records, panels = official_inputs("cuda")
    bias_model, _, _ = frozen_bias(RF19, "cuda")
    kernel = window("cuda")
    results = {}
    controls = name in ("identity", "highpass", "projection", "radflow_rf19")
    if not controls:
        model = model.cuda().eval()
        batch = prediction_batch(model, panels["archived"][:1], len(records), out / "inference_batch.json")
    if name == "radflow_rf19":
        folder = RF19 / "rounds/r05"
        decision = load(folder / "decision_metrics.json")
        checkpoint = folder / "weights/mean.pt"
        if digest(checkpoint) != decision["sha256"]:
            raise ValueError("RF19 formal checkpoint digest changed")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model, rad_bias, _, _ = frozen(RF19, state["config"])
        model.load_state_dict(state["state"], strict=True)
        option = decision["option"]
    for condition in ("archived", "generated_script", "clean"):
        observed = panels[condition]
        truth = panels["clean"]
        if name == "identity":
            restored = observed
        elif name == "highpass":
            restored = offset_median(observed).float()
        elif name == "projection":
            from .engine import observe

            n, _, height, width = observed.shape
            rs = observed.new_zeros((n, height), dtype=torch.float64)
            cs = observed.new_zeros((n, width), dtype=torch.float64)
            restored = observe(dict(image=observed, row_center=rs, row_radius=rs, column_center=cs, column_radius=cs,
                                    supported=torch.zeros(n,device=observed.device,dtype=torch.bool)), "projected")["restored"]
        elif name == "radflow_rf19":
            predicted = []
            for ref, raw in zip(truth.split(1), observed.split(1), strict=True):
                _, _, bias, prior, _, support = example(model, rad_bias, ref, raw)
                predicted.append(model(raw,bias,prior,support,option["strength"],option["kind"]))
            restored = torch.cat(predicted)
        else:
            restored = torch.cat([model(observed[part]).float() for part in batches(len(observed), batch)])
        if restored.shape != truth.shape or not torch.isfinite(restored).all():
            raise ValueError(f"Invalid restored shape or values: {name}/{condition}")
        rows = []
        for item, ref, raw, pred in zip(records, truth.split(1), observed.split(1), restored.split(1), strict=True):
            bias = bias_model(raw)[0]
            enabled = torch.ones_like(raw[..., :1, :], dtype=torch.bool)
            row = statistics(ref, pred, bias, reference_masks(ref), enabled, kernel)
            row.update(radiometric_components(pred.clamp(0,1), ref, spectrum=True))
            row["exact_input"] = bool(torch.equal(pred, raw))
            row["vertical_gradient_mae_dn"] = float((pred.clamp(0,1).diff(dim=-2)-ref.diff(dim=-2)).abs().mean()*255)
            rows.append({"id": item[0], **row})
        # Identical images have infinite PSNR. Keep exact counts and do not substitute finite PSNR.
        pooled = summarize([{name: {**row, "author_scores": {**row["author_scores"],
                            "psnr": row["author_scores"]["psnr"] or 0.}}} for row in rows])[name]
        exact_psnr = sum(row["author_scores"]["psnr"] is None for row in rows)
        if exact_psnr:
            pooled["author_scores"]["psnr"] = None
        pooled["exact_psnr_frames"] = exact_psnr
        pooled["exact_input_frames"] = sum(row["exact_input"] for row in rows)
        pooled["vertical_gradient_mae_dn"] = float(np.mean([row["vertical_gradient_mae_dn"] for row in rows]))
        results[condition] = {"summary": pooled, "rows": rows}
        print(f"{name} {condition} {len(rows)} frames", flush=True)
        if dump_predictions:
            torch.save(restored.clamp(0,1).cpu(), out / f"{condition}-predictions.pt")
    save(out / "metrics.json", results)
    return results
