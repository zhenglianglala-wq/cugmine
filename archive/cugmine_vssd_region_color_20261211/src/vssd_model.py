"""High-resolution VSSD with learned region affinity and class-specific geometry."""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import torch
from torch import nn
from torch.nn import functional as F

from models import layer, like

LAND = (0, 1, 4)
ROAD, WATER = 3, 5
EDGES = ((0, 1), (1, -1), (1, 0), (1, 1))
IGNORE = 255


def neighbor(x, dy, dx):
    """Return the neighbor at each cell with a separate validity map."""
    shifted = torch.roll(x, shifts=(-dy, -dx), dims=(-2, -1))
    valid = torch.ones_like(x[:, :1], dtype=torch.bool)
    if dy > 0:
        valid[..., -dy:, :] = False
    if dx > 0:
        valid[..., -dx:] = False
    elif dx < 0:
        valid[..., :-dx] = False
    return shifted, valid


class RegionAffinity(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.node = layer(channels, 48, 1)
        self.read = nn.Conv2d(48, len(LAND), 1)
        self.edge = nn.Sequential(layer(96, 32, 1), nn.Conv2d(32, 1, 1))

    def forward(self, features, step):
        node = self.node(F.avg_pool2d(features, step))
        merged = node
        count = torch.ones_like(node[:, :1])
        edges = []
        for dy, dx in EDGES:
            other, valid = neighbor(node, dy, dx)
            score = self.edge(torch.cat(((node - other).abs(), node * other), dim=1))
            weights = score.sigmoid() * valid
            merged = merged + weights * other + torch.roll(weights * node, (dy, dx), (-2, -1))
            count = count + weights + torch.roll(weights, (dy, dx), (-2, -1))
            edges.append(score)
        return self.read(merged / count), torch.cat(edges, dim=1)


class VSSDSegmenter(nn.Module):
    def __init__(self, names, variant, weights):
        super().__init__()
        from classification.models.mamba2 import Backbone_VMAMBA2

        if names != ['grass', 'forest', 'building', 'road', 'bare', 'water']:
            raise ValueError('Expected the CUGmine native class order')
        self.variant = variant
        self.use_geometry = variant in ('vssd_region_geometry', 'vssd_region_geometry_color')
        self.use_color = variant in ('vssd_region_color', 'vssd_region_geometry_color')
        self.encoder = Backbone_VMAMBA2(
            embed_dim=96, depths=(2, 2, 8, 2), num_heads=(4, 4, 8, 16),
            simple_downsample=False, simple_patch_embed=False, ssd_expansion=1,
            ssd_chunk_size=256, linear_attn_duality=True,
            attn_types=['mamba2', 'mamba2', 'mamba2', 'standard'],
            bidirection=False, drop_path_rate=0.2, async_state=[12, 24, 48, 64],
            mlp_ratio=3.0, rmt_downsample=True, rmt_patch_embed=True, use_cpe=True,
            ssd_linear_norm=True, exp_da=True, rope=True, ssd_positve_dA=True,
        )
        state = torch.load(Path(weights), map_location='cpu', weights_only=True)['state_dict']
        compatible = {k: v for k, v in self.encoder.state_dict().items() if k in state and v.shape == state[k].shape}
        params = dict(self.encoder.named_parameters())
        missing = [k for k in params if k not in compatible and not k.startswith('outnorm')]
        if missing:
            raise ValueError(f'VSSD checkpoint omits backbone parameters: {missing}')
        self.encoder.load_state_dict({k: state[k] for k in compatible}, strict=False)
        self.pretrain_coverage = sum(params[k].numel() for k in compatible if k in params) / sum(
            v.numel() for v in params.values()
        )

        self.lateral = nn.ModuleList(layer(width, 96, 1) for width in (96, 192, 384, 768))
        self.progressive = nn.ModuleList(layer(192, 96) for _ in range(3))
        self.rgb = nn.Sequential(nn.PixelUnshuffle(2), layer(12, 32))
        self.fine = layer(128, 64)
        self.classifier = nn.Conv2d(64, 6, 1)

        if variant != 'vssd_base':
            self.region16 = RegionAffinity(96)
            self.region32 = RegionAffinity(96)
            self.context_scale = nn.Conv2d(96, 2, 1)
        if self.use_geometry:
            self.road_features = layer(96, 48)
            self.road_primitives = nn.Conv2d(48, 6, 1)
            self.geometry = layer(64 + 6 + 2, 48)
            self.water_fields = nn.Conv2d(64, 2, 1)
            self.road_delta = nn.Conv2d(48, 1, 1)
            self.water_delta = nn.Conv2d(48, 1, 1)
            for head in (self.road_delta, self.water_delta):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        if self.use_color:
            from land_color import LandColorCorrection
            self.land_color = LandColorCorrection(LAND)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def forward(self, rgb, domain, enabled=True, *, color_enabled=True):
        if domain != 'cugmine':
            raise ValueError(f'Unexpected domain: {domain}')
        normalized = (rgb - self.mean) / self.std
        pyramid = [project(x.as_subclass(torch.Tensor)) for project, x in zip(self.lateral, self.encoder(normalized))]
        fused = pyramid[-1]
        for local, mix in zip(reversed(pyramid[:-1]), self.progressive):
            fused = local + mix(torch.cat((local, like(fused, local)), dim=1))
        detail = self.rgb(normalized)
        fine = self.fine(torch.cat((detail, like(fused, detail)), dim=1))
        base = like(self.classifier(fine), rgb).float()
        result = {'base': base}
        if self.variant == 'vssd_base' or not enabled:
            return base, result

        scales = (self.region16(fused, 4), self.region32(fused, 8))
        scale_weights = self.context_scale(fused).float().softmax(1)
        land = sum(like(posterior, base).float() * like(scale_weights[:, i:i + 1], base)
                   for i, (posterior, _) in enumerate(scales))
        family = base[:, LAND]
        logits = base.clone()
        logits[:, LAND] = (family + land).log_softmax(1) + family.logsumexp(1, keepdim=True)
        result['regions'] = scales
        if self.use_geometry:
            primitives = self.road_primitives(self.road_features(fused)).float()
            water = self.water_fields(fine).float()
            road = torch.cat((primitives[:, :5].sigmoid(), primitives[:, 5:6].sigmoid()), dim=1)
            water_evidence = torch.cat((water[:, :1].sigmoid(), water[:, 1:].tanh()), dim=1)
            geometric = self.geometry(torch.cat((fine, like(road, fine), water_evidence), dim=1))
            logits[:, ROAD:ROAD + 1] += like(self.road_delta(geometric), base)
            logits[:, WATER:WATER + 1] += like(self.water_delta(geometric), base)
            result.update(road_primitives=primitives, water_interior=like(water[:, 0:1], base),
                          water_distance=like(water[:, 1:2], base))
        if self.use_color and color_enabled:
            logits, color_diagnostics = self.land_color(rgb, fine, logits)
            result.update(color_diagnostics)
        return logits, result


def road_targets(labels):
    """Rasterize skeleton nodes, cross-cell edges and widths at stride four."""
    road = labels == ROAD
    center = skeletonize(road)
    y, x = np.nonzero(center)
    h, w = labels.shape
    target = np.zeros((6, h // 4, w // 4), dtype=np.float32)
    target[0, y // 4, x // 4] = 1
    if not len(y):
        return target
    distance = ndi.distance_transform_edt(road)
    np.maximum.at(target[5], (y // 4, x // 4), (distance[y, x] / 12).clip(0, 1))
    for sy, sx in EDGES:
        yy, xx = y + sy, x + sx
        keep = (yy < h) & (xx >= 0) & (xx < w)
        yn, xn = yy[keep], xx[keep]
        yp, xp = y[keep], x[keep]
        attached = center[yn, xn]
        old_y, old_x = yp[attached] // 4, xp[attached] // 4
        new_y, new_x = yn[attached] // 4, xn[attached] // 4
        for i, (dy, dx) in enumerate(EDGES, 1):
            forward = (new_y - old_y == dy) & (new_x - old_x == dx)
            reverse = (old_y - new_y == dy) & (old_x - new_x == dx)
            target[i, old_y[forward], old_x[forward]] = 1
            target[i, new_y[reverse], new_x[reverse]] = 1
    return target


def valid_mean(loss, mask):
    keep = mask.to(loss.dtype).expand_as(loss)
    return (loss * keep).sum() / keep.sum().clamp_min(1)


def balanced_binary(logits, target, valid):
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    pos, neg = valid & (target > 0.5), valid & (target <= 0.5)
    denom = (pos.any().float() + neg.any().float()).clamp_min(1)
    return (valid_mean(loss, pos) + valid_mean(loss, neg)) / denom


def auxiliary_loss(aux, label, target):
    valid = label[:, None] != IGNORE
    land = torch.stack([label == index for index in LAND], dim=1).float()
    region_loss = label.new_zeros((), dtype=torch.float32)
    for posterior, edges in aux['regions']:
        composition = F.adaptive_avg_pool2d(land, posterior.shape[-2:])
        mass = composition.sum(1, keepdim=True)
        mixture = composition / mass.clamp_min(1e-6)
        mixture_loss = -(mixture * posterior.float().log_softmax(1)).sum(1, keepdim=True)
        region_loss += .11 * valid_mean(mixture_loss, mass > 0.4)
        for i, (dy, dx) in enumerate(EDGES):
            related, support = neighbor(mixture, dy, dx)
            related_mass, _ = neighbor(mass, dy, dx)
            affinity = (mixture * related).sum(1, keepdim=True).clamp(0, 1)
            edge_loss = F.binary_cross_entropy_with_logits(edges[:, i:i + 1].float(), affinity, reduction='none')
            region_loss += .02 * valid_mean(edge_loss, support & (mass > 0.4) & (related_mass > 0.4))
    total = region_loss
    if 'color_logits' in aux:
        from land_color import land_color_loss
        total = total + land_color_loss(aux, label, LAND)
    if 'road_primitives' not in aux:
        return total
    road = aux['road_primitives']
    centers = target['road'][:, :1]
    road_valid = F.avg_pool2d(valid.float(), 4) == 1
    road_loss = balanced_binary(road[:, :1], centers, road_valid)
    for i, (dy, dx) in enumerate(EDGES, 1):
        other_valid, support = neighbor(road_valid, dy, dx)
        road_loss += .25 * balanced_binary(road[:, i:i + 1], target['road'][:, i:i + 1],
                                          support & road_valid & other_valid)
    width_loss = F.smooth_l1_loss(road[:, 5:6].sigmoid(), target['road'][:, 5:6], reduction='none')
    road_loss += .3 * valid_mean(width_loss, road_valid & (centers > 0))
    sdf = target['water'][:, None]
    water = balanced_binary(aux['water_interior'], (label[:, None] == WATER).float(), valid)
    boundary_loss = F.smooth_l1_loss(aux['water_distance'].tanh(), sdf, reduction='none')
    near_shore = sdf.abs() < .75
    water += valid_mean(boundary_loss, valid & near_shore)
    return total + .15 * road_loss + .15 * water
