"""Calibrate VSSD's grass, forest and bare-ground scores with RGB evidence."""
import torch
from torch import nn
from torch.nn import functional as F

from models import layer, like


def color_measurements(rgb):
    """Eight quarter-resolution cues from linear RGB and local contrast."""
    rgb = rgb.float()
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))
    r, g, b = F.avg_pool2d(linear, 4).split(1, dim=1)
    lr, lg, lb = ((x + 0.006).log() for x in (r, g, b))
    chroma = torch.cat((lg - lr, lg - lb), dim=1)
    log_light = (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.006).log()

    def local_delta(x, kernel):
        return x - F.avg_pool2d(x, kernel, 1, kernel // 2, count_include_pad=False)

    return torch.cat((
        chroma, local_delta(chroma, 5), local_delta(chroma, 9),
        log_light + 2.0, local_delta(log_light, 5),
    ), dim=1)


class LandColorCorrection(nn.Module):
    def __init__(self, land):
        super().__init__()
        self.land = land
        self.color_encoder = nn.Sequential(layer(8, 24, 3), layer(24, 24, 3))
        self.color_classes = nn.Conv2d(24, len(land), 1)
        self.local_context = layer(64, 24, 1)
        self.reliability = nn.Sequential(layer(24 + 24 + 3, 24, 3), nn.Conv2d(24, 1, 1))
        self.gain = nn.Parameter(torch.tensor(-1.5))

    def color(self, rgb):
        features = self.color_encoder(color_measurements(rgb))
        return features, self.color_classes(features).float()

    def forward(self, rgb, fine, logits):
        color_features, color_logits = self.color(rgb)
        land = logits[:, self.land].float()
        conditional = land.log_softmax(1)
        base_quarter = F.avg_pool2d(conditional, 4)
        context = self.local_context(F.avg_pool2d(fine, 2))
        quality = self.reliability(torch.cat((color_features, context, base_quarter.exp()), dim=1)).float()
        reliability = quality.sigmoid()
        color_delta = color_logits - color_logits.mean(1, keepdim=True)
        evidence = self.gain.sigmoid() * like(reliability * color_delta.tanh(), land)

        # Keep the same family probability: color reallocates scores among the
        # three land classes, and the other three class logits are untouched.
        adjusted = logits.clone()
        adjusted[:, self.land] = (land + evidence).log_softmax(1) + land.logsumexp(1, keepdim=True)
        aux = {'color_logits': color_logits, 'color_gate_logits': quality,
               'color_before_quarter': base_quarter,
               'color_after_quarter': F.avg_pool2d(adjusted[:, self.land].log_softmax(1), 4)}
        if self.training:
            shape = (rgb.size(0), 1, 1, 1)
            exposure = rgb.new_empty(shape).uniform_(0.72, 1.28)
            white_balance = rgb.new_empty((rgb.size(0), 3, 1, 1)).uniform_(0.86, 1.14)
            perturbed = (rgb * exposure * white_balance).clamp(0, 1)
            _, aux['color_perturbed_logits'] = self.color(perturbed)
        else:
            aux['color_before_logits'] = logits
        return adjusted, aux


def mean_for_present_classes(values, labels, valid, classes):
    masks = torch.stack([valid & (labels == i) for i in range(classes)], dim=1).to(values.dtype)
    counts = masks.sum((0, 2, 3))
    means = (masks * values[:, None]).sum((0, 2, 3)) / counts.clamp_min(1)
    return means.sum() / (counts > 0).sum().clamp_min(1)


def land_color_loss(aux, target, land):
    composition = F.avg_pool2d(torch.stack([target == c for c in land], dim=1).float(), 4)
    support, category = composition.max(1)
    valid = support >= 0.75
    color = aux['color_logits']
    before = aux['color_before_quarter']
    after = aux['color_after_quarter']
    perturbation = aux['color_perturbed_logits']

    def balanced(values, keep=valid):
        return mean_for_present_classes(values, category, keep, len(land))

    ce_color = balanced(F.cross_entropy(color, category, reduction='none'))
    ce_perturbation = balanced(F.cross_entropy(perturbation, category, reduction='none'))
    pair_loss = color.new_zeros(())
    # Both label directions receive equal weight when they are present.
    for left, right in ((0, 1), (0, 2)):
        margin = after[:, left] - after[:, right]
        signed_margin = torch.where(category == left, margin, -margin)
        eligible = valid & ((category == left) | (category == right))
        pair_loss = pair_loss + balanced(F.softplus(0.40 - signed_margin), eligible)

    with torch.no_grad():
        color_right = color.argmax(1) == category
        base_right = before.argmax(1) == category
        disputed = valid & (color_right != base_right)
        matched = valid & color_right
        teacher = color.softmax(1)
    gate_loss = F.binary_cross_entropy_with_logits(
        aux['color_gate_logits'][:, 0], color_right.to(color.dtype), reduction='none'
    )
    consistency = F.kl_div(perturbation.log_softmax(1), teacher, reduction='none').sum(1)
    return (
        0.12 * (ce_color + ce_perturbation) / 2 + 0.08 * pair_loss / 2
        + 0.04 * balanced(gate_loss, disputed) + 0.03 * balanced(consistency, matched)
    )
