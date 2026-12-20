"""Scene parsing and readout correction diagnostics on a fixed radiometric scale."""

import math
import torch
from torch.nn import functional as F


THRESHOLDS = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def boundaries(labels, valid):
    edge = torch.zeros_like(valid)
    horizontal = (labels[:, 1:] != labels[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    vertical = (labels[1:, :] != labels[:-1, :]) & valid[1:, :] & valid[:-1, :]
    edge[:, 1:] |= horizontal
    edge[:, :-1] |= horizontal
    edge[1:, :] |= vertical
    edge[:-1, :] |= vertical
    return edge


class SegmentationMetrics:
    def __init__(self, classes):
        self.classes = classes
        self.confusion = torch.zeros(classes, classes, dtype=torch.int64)
        self.total = self.certified = self.certified_correct = self.eligible = 0
        self.curve = [[0, 0, 0, 0, 0] for _ in THRESHOLDS]

    def add(self, output, target, ignore, eligible, selection=False):
        target = target[0].cpu()
        predicted = output['label'][0, 0].cpu()
        valid = target != ignore
        pairs = self.classes * target[valid] + predicted[valid]
        self.confusion += torch.bincount(pairs, minlength=self.classes**2).reshape(self.classes, self.classes)
        self.total += int(valid.sum())
        if selection:
            return
        stable = output['stable'][0, 0].cpu()
        correct = predicted == target
        self.eligible += int(valid.sum()) if eligible else 0
        self.certified += int((valid & stable).sum())
        self.certified_correct += int((valid & stable & correct).sum())
        if output['slopes'] is not None:
            score = output['margin'][0, 0].cpu()
        else:
            nominal = output['logits'][0].topk(2, dim=0).values.cpu()
            score = nominal[0] - nominal[1]
        truth_edge = boundaries(target, valid)
        predicted_edge = boundaries(predicted, valid)
        for threshold, row in zip(THRESHOLDS, self.curve, strict=True):
            selected = valid & (score > threshold)
            row[0] += int(selected.sum())
            row[1] += int((selected & ~correct).sum())
            row[2] += int((selected & predicted_edge & truth_edge).sum())
            row[3] += int((selected & predicted_edge).sum())
            row[4] += int(truth_edge.sum())

    def merge(self, other):
        self.confusion += other.confusion
        self.total += other.total
        self.certified += other.certified
        self.certified_correct += other.certified_correct
        self.eligible += other.eligible
        for row, additions in zip(self.curve, other.curve, strict=True):
            for index, value in enumerate(additions):
                row[index] += value

    @staticmethod
    def confusion_scores(matrix):
        support = matrix.sum(1)
        union = support + matrix.sum(0) - matrix.diag()
        iou = matrix.diag() / union.clamp_min(1)
        total = support.sum().item()
        return {'miou': iou[union > 0].mean().item() if total else None,
                'macc': (matrix.diag() / support.clamp_min(1))[support > 0].mean().item() if total else None,
                'fwiou': (iou * support).sum().item() / total if total else None,
                'iou_by_id': [value.item() if present else None for value, present in zip(iou, union > 0)]}

    def result(self, report_without_background=False):
        matrix = self.confusion.to(torch.float64)
        curve = []
        for threshold, (selected, errors, intersection, predicted, truth) in zip(THRESHOLDS, self.curve, strict=True):
            curve.append({'threshold': threshold, 'coverage': fraction(selected, self.total),
                          'risk': fraction(errors, selected), 'boundary_f1': fraction(2 * intersection, predicted + truth)})
        result = {
            'valid_pixels': self.total, 'eligible_fraction': fraction(self.eligible, self.total),
            **self.confusion_scores(matrix),
            'stable_fraction': fraction(self.certified, self.total),
            'stable_and_correct_fraction': fraction(self.certified_correct, self.total),
            'risk_coverage': curve,
        }
        if report_without_background:
            matrix[0] = 0
            scores = self.confusion_scores(matrix)
            ids = [value for value in scores['iou_by_id'][1:] if value is not None]
            support = matrix.sum(1)[1:]
            diagonal = matrix.diag()[1:]
            result['foreground_ignore_id_0'] = {
                'miou': sum(ids) / len(ids) if ids else None,
                'macc': (diagonal[support > 0] / support[support > 0]).mean().item() if ids else None,
                'iou_by_native_id_1_to_14': scores['iou_by_id'][1:],
            }
        return result


def gradients(image):
    return image[..., 1:, :] - image[..., :-1, :], image[..., :, 1:] - image[..., :, :-1]


def ssim(image, reference):
    size = min(11, *image.shape[-2:])
    if size % 2 == 0:
        size -= 1
    coord = torch.arange(size, dtype=image.dtype, device=image.device) - size // 2
    kernel = (-coord.square() / (2 * 1.5**2)).exp()
    kernel /= kernel.sum()
    window = (kernel[:, None] * kernel[None, :])[None, None]
    mu = F.conv2d(image, window)
    target_mu = F.conv2d(reference, window)
    var = F.conv2d(image.square(), window) - mu.square()
    target_var = F.conv2d(reference.square(), window) - target_mu.square()
    cov = F.conv2d(image * reference, window) - mu * target_mu
    return (((2 * mu * target_mu + 0.01**2) * (2 * cov + 0.03**2)) /
            ((mu.square() + target_mu.square() + 0.01**2) * (var + target_var + 0.03**2))).mean().item()


def correction_metrics(sample, obs):
    image = obs['restored']
    grad_r, grad_c = gradients(image)
    roughness = (grad_r.abs().sum() + grad_c.abs().sum()).item() / max(image.abs().sum().item(), 1e-12)
    result = {'roughness': roughness, 'row_profile_rms': image.mean(-1).std(correction=0).item(),
              'column_profile_rms': image.mean(-2).std(correction=0).item()}
    if 'clean' not in sample:
        source_r, source_c = gradients(sample['image'])
        for axis, corrected, source in (('row', grad_r, source_r), ('column', grad_c, source_c)):
            strong = source.abs() > 0.05
            result[f'input_strong_{axis}_gradient_change'] = (
                (corrected[strong] - source[strong]).abs().mean().item() if strong.any() else None)
    if 'clean' in sample:
        clean = sample['clean']
        mse = (image - clean).square().mean().item()
        clean_r, clean_c = gradients(clean)
        result.update(mse=mse, psnr=-10 * math.log10(mse) if mse else None,
                      exact_match=(mse == 0), ssim=ssim(image, clean),
                      row_gradient_error=(grad_r - clean_r).abs().mean().item(),
                      column_gradient_error=(grad_c - clean_c).abs().mean().item())
        if obs['supported'].item():
            inside = (clean >= obs['lower'] - 1e-12) & (clean <= obs['upper'] + 1e-12)
            result['reference_pixel_envelope_fraction'] = inside.to(torch.float64).mean().item()
            result['reference_in_entire_pixel_envelope'] = bool(inside.all())
            residual = clean - obs['calibrated']
            global_mean = residual.mean((-2, -1), keepdim=True)
            rows = residual.mean(-1, keepdim=True) - global_mean
            columns = residual.mean(-2, keepdim=True) - global_mean
            result['reference_in_joint_box'] = bool(
                ((residual - rows - columns).abs().max() <= 1e-10)
                & (rows[:, 0, :, 0].abs() <= obs['row_radius'] + 1e-10).all()
                & (columns[:, 0, 0, :].abs() <= obs['column_radius'] + 1e-10).all()
            )
    return result
