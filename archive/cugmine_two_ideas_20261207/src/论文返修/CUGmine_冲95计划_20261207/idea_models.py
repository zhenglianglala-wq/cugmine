"""Independent color-isolation and coarse-to-fine boundary experiments."""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .model import CLASSES, CUGRegionContourSegmenter, local_convolution, pointwise, resize


def full_label_mixture(labels, classes, size):
    valid = labels != 255
    categorical = F.one_hot(labels.masked_fill(~valid, 0), classes).permute(0, 3, 1, 2).float()
    categorical = F.adaptive_avg_pool2d(categorical * valid[:, None], size)
    return categorical, categorical.sum(dim=1, keepdim=True)


def weighted_regions(masks, features):
    weights = masks.flatten(2)
    vectors = features.flatten(2).transpose(1, 2)
    return torch.bmm(weights, vectors) / weights.sum(-1, keepdim=True).clamp_min(1e-5)


class ColorIsolationSegmenter(CUGRegionContourSegmenter):
    """Use recolored views for proposals, then reclassify masked foreground in context."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        classes = self.classify.out_channels
        self.color_features = nn.Sequential(pointwise(12, 24), local_convolution(24, 3))
        self.color_proposal = nn.Conv2d(24, classes, 1)
        self.context = nn.Linear(128, 24)
        self.identify = nn.Sequential(nn.Linear(24 + 48 + 24, 64), nn.GELU(),
                                      nn.Linear(64, classes))

    def apply_idea(self, rgb, fine, region, scores, contour, labels):
        raw = F.avg_pool2d(rgb, 2)
        red, green, blue = raw.split(1, dim=1)
        luminance = .2126 * red + .7152 * green + .0722 * blue
        opponent = torch.cat((green - red, blue - red, 2 * green - red - blue), dim=1)
        with_color_space = (.5 + opponent / (red + green + blue + .1)).clamp(0, 1)
        normalized = (raw / (luminance + .1) * .48).clamp(0, 1)
        light = raw.clamp_min(.001).sqrt()
        features = self.color_features(torch.cat((raw, with_color_space, normalized, light), dim=1))
        color_scores = self.color_proposal(features).float()
        proposals = (scores.float() + color_scores).softmax(dim=1)
        masks = proposals.square()
        local = weighted_regions(masks, features.float())
        semantic = weighted_regions(masks, fine.float())
        context = self.context(region.mean((-2, -1))).float()[:, None, :].expand(-1, proposals.shape[1], -1)
        region_scores = self.identify(torch.cat((local, semantic, context), dim=-1)).float()
        classified = region_scores.softmax(dim=-1)
        votes = torch.bmm(classified.transpose(1, 2), proposals.flatten(2)).reshape_as(proposals)
        corrected = scores.float() + 0.4 * color_scores + 0.45 * votes.clamp_min(1e-6).log()
        aux_loss = None
        if labels is not None:
            true_regions, valid_mass = full_label_mixture(labels, scores.shape[1], scores.shape[-2:])
            weight = masks.detach()
            target = weighted_regions(weight, true_regions)
            target = target / target.sum(-1, keepdim=True).clamp_min(1e-5)
            region_confidence = weighted_regions(weight, valid_mass).squeeze(-1)
            cross_entropy = -(target * region_scores.log_softmax(dim=-1)).sum(-1)
            aux_loss = (cross_entropy * region_confidence).sum() / region_confidence.sum().clamp_min(1)
        return corrected, aux_loss, {'proposals':proposals, 'region_class_probability':classified}

    def save_example(self, rgb, prediction, diagnostics, folder):
        image = (rgb[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
        final = prediction[0].detach().cpu().numpy()
        folder.mkdir(parents=True, exist_ok=True)
        proposal = F.interpolate(diagnostics['proposals'], size=final.shape, mode='bilinear',
                                 align_corners=False).argmax(1)[0].cpu().numpy()
        for group, labels in [('proposal', proposal), ('reclassified', final)]:
            for i,name in enumerate(CLASSES):
                alpha = ((labels == i) * 255).astype(np.uint8)
                cutout = np.dstack((np.where(alpha[..., None] > 0, image, 0), alpha))
                Image.fromarray(cutout).save(folder / f'{group}_{i}_{name}.png')


class BoundaryBandSegmenter(CUGRegionContourSegmenter):
    """Make signed edits in successively narrower bands around predicted contours."""

    radii = (8, 4, 2)  # At stride two, radii are 16, 8, and 4 input pixels.

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        classes = self.classify.out_channels
        self.context = pointwise(128, 16)
        self.edit = nn.ModuleList(nn.Sequential(pointwise(48 + 16 + classes + 2, 48),
                                                local_convolution(48, 3), nn.Conv2d(48, classes, 1))
                                  for _ in self.radii)
        for stage in self.edit:
            nn.init.zeros_(stage[-1].weight)
            nn.init.zeros_(stage[-1].bias)

    def apply_idea(self, rgb, fine, region, scores, contour, labels):
        corrected = scores.float()
        context = resize(self.context(region), fine)
        bands = []
        aux_loss = scores.new_zeros((), dtype=torch.float32) if labels is not None else None
        if labels is not None:
            target, valid_mass = full_label_mixture(labels, scores.shape[1], scores.shape[-2:])
        for radius, edit in zip(self.radii, self.edit):
            probability = corrected.softmax(dim=1)
            predicted = F.one_hot(corrected.detach().argmax(1), scores.shape[1]).permute(0, 3, 1, 2).float()
            kernel = 2 * radius + 1
            dilation = F.max_pool2d(predicted, kernel, stride=1, padding=radius)
            erosion = -F.max_pool2d(-predicted, kernel, stride=1, padding=radius)
            band = (dilation - erosion).amax(dim=1, keepdim=True)
            change = edit(torch.cat((fine, context, probability, contour.sigmoid(), band), dim=1)).float()
            corrected = corrected + torch.tanh(change) * (2.0 * band)
            bands.append(band)
            if labels is not None:
                pixel_loss = -(target * corrected.log_softmax(dim=1)).sum(dim=1, keepdim=True)
                aux_loss = aux_loss + (pixel_loss * band).sum() / (valid_mass * band).sum().clamp_min(1)
        if labels is not None:
            aux_loss = aux_loss / len(self.radii)
        return corrected, aux_loss, {'bands':bands}

    def save_example(self, rgb, prediction, diagnostics, folder):
        image = (rgb[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / 'rgb.png')
        for radius, band in zip(self.radii, diagnostics['bands']):
            visible = F.interpolate(band, size=image.shape[:2], mode='nearest')[0, 0].cpu().numpy() > .5
            overlay = image.copy()
            overlay[visible] = (0.5 * overlay[visible] + 0.5 * np.array([255,184,45])).astype(np.uint8)
            Image.fromarray(overlay).save(folder / f'band_radius_{2 * radius}px.png')


def forward_variant(model, rgb, labels=None, *, enabled=True):
    fine, region, area = model.extract_fields(rgb)
    contour = model.contour(fine)
    base = model.classify(fine)
    if enabled:
        logits, aux, diagnostics = model.apply_idea(rgb, fine, region, base, contour, labels)
    else:
        logits, aux, diagnostics = base, None, {}
    return resize(logits, rgb), area, resize(contour, rgb), resize(base, rgb), aux, diagnostics
