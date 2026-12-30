"""CUGmine class queries and overlapping native-resolution detail decoding."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models import layer, like


class ClassQuerySegmenter(nn.Module):
    variant = 'class_queries'
    width = 96
    heads = 4
    slots = 3

    def __init__(self, class_names, weights):
        super().__init__()
        from torchvision.models import convnext_small

        classes = len(class_names['cugmine'])
        encoder = convnext_small(weights=None)
        encoder.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.encoder = encoder.features
        self.lateral = nn.ModuleList(layer(c, self.width, 1) for c in (96, 192, 384, 768))
        self.rgb = nn.Sequential(nn.PixelUnshuffle(2), layer(12, 32))
        self.pixel = layer(self.width + 32, self.width)
        self.classify = nn.Conv2d(self.width, classes, 1)
        self.queries = nn.Parameter(torch.randn(classes, self.slots, self.width) * 0.15)
        self.global_read = nn.MultiheadAttention(self.width, self.heads, batch_first=True)
        self.region_read = nn.MultiheadAttention(self.width, self.heads, batch_first=True)
        self.global_norm = nn.LayerNorm(self.width)
        self.region_norm = nn.LayerNorm(self.width)
        self.query_projection = nn.Linear(self.width, self.width)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def forward(self, rgb, domain, enabled=True):
        if domain != 'cugmine':
            raise ValueError(f'Unexpected domain: {domain}')
        normalized = (rgb - self.mean) / self.std
        x = normalized
        pyramid = []
        for i, stage in enumerate(self.encoder):
            x = stage(x)
            if i % 2 == 1:
                pyramid.append(x)
        p4, p8, p16, p32 = [project(x) for project, x in zip(self.lateral, pyramid)]
        p16 = p16 + like(p32, p16)
        p8 = p8 + like(p16, p8)
        p4 = p4 + like(p8, p4)
        local = self.rgb(normalized)
        fine = self.pixel(torch.cat((like(p4, local), local), dim=1))
        base = like(self.classify(fine), rgb)
        if not enabled:
            return base, {'base': base}

        batch, channels = fine.shape[:2]
        memory = p16.flatten(2).transpose(1, 2)
        pixels = p8.flatten(2).transpose(1, 2)
        query = self.queries.flatten(0, 1)[None].expand(batch, -1, -1)
        coarse, _ = self.global_read(query, memory, memory, need_weights=False)
        query = self.global_norm(query + coarse)
        similarity = torch.bmm(F.normalize(query.float(), dim=-1),
                               F.normalize(pixels.float(), dim=-1).transpose(1, 2))
        bias = (6 * (similarity - similarity.amax(dim=-1, keepdim=True))).detach()
        bias = bias.repeat_interleave(self.heads, dim=0).to(query.dtype)
        context, _ = self.region_read(query, pixels, pixels, attn_mask=bias, need_weights=False)
        query = self.query_projection(self.region_norm(query + context)).float()
        normalized_queries = F.normalize(query, dim=-1)
        pixel_masks = 10 * torch.bmm(normalized_queries, F.normalize(fine.float().flatten(2), dim=1))
        masks = pixel_masks.reshape(batch, -1, self.slots, *fine.shape[-2:])
        class_masks = masks.logsumexp(dim=2) - math.log(self.slots)
        grouped = normalized_queries.reshape(batch, -1, self.slots, channels)
        overlap = grouped @ grouped.transpose(-1, -2)
        pair_mask = torch.triu(torch.ones_like(overlap, dtype=torch.bool), diagonal=1)
        diversity = overlap[pair_mask].clamp_min(0).square().mean()
        return like(class_masks, rgb), {'base': base, 'query_diversity': diversity}


class OverlapZoomSegmenter(nn.Module):
    variant = 'overlap_zoom'

    def __init__(self, class_names, weights):
        super().__init__()
        from dinov2.hub.backbones import dinov2_vitb14

        classes = len(class_names['cugmine'])
        self.encoder = dinov2_vitb14(pretrained=False)
        self.encoder.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.context = layer(2 * 768, 96, 1)
        self.global_scores = nn.Conv2d(96, classes, 1)
        self.native = nn.Sequential(nn.PixelUnshuffle(2), layer(12, 40), layer(40, 40))
        self.native4 = layer(40, 64, stride=2)
        self.native8 = layer(64, 96, stride=2)
        self.local_decode = layer(96 + 64 + 40 + 96 + 1, 64)
        self.local_mix = layer(64, 48)
        self.correction = nn.Conv2d(48, classes, 1)
        self.scale_gate = nn.Conv2d(48, 1, 1)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def forward(self, rgb, domain, enabled=True):
        if domain != 'cugmine':
            raise ValueError(f'Unexpected domain: {domain}')
        x = (rgb - self.mean) / self.std
        height, width = rgb.shape[-2:]
        global_size = tuple(s // 32 * 14 for s in (height, width))
        global_image = F.interpolate(x, size=global_size, mode='bilinear', align_corners=False, antialias=True)
        taps = self.encoder.get_intermediate_layers(global_image, n=[5, 11], reshape=True)
        coarse = self.context(torch.cat(taps, dim=1))
        coarse_logits = self.global_scores(coarse)
        base = like(coarse_logits, rgb)
        if not enabled:
            return base, {'base': base}

        # The same native pixels receive local predictions in overlapping windows,
        # while the low-resolution DINO pass sees the entire tile once.
        half = (height // 2, width // 2)
        tile = tuple(max(16, int(s * 0.625) // 8 * 8) for s in half)
        coarse_half = F.interpolate(coarse, size=half, mode='bilinear', align_corners=False)
        probability = coarse_logits.float().softmax(1)
        entropy = -(probability * probability.clamp_min(1e-6).log()).sum(1, keepdim=True)
        entropy = like(entropy, coarse_half)
        vertical = torch.hann_window(tile[0], periodic=False, device=x.device).clamp_min(0.08)
        horizontal = torch.hann_window(tile[1], periodic=False, device=x.device).clamp_min(0.08)
        taper = vertical[:, None] * horizontal[None, :]
        stitched = 0
        support = 0
        for top in (0, half[0] - tile[0]):
            for left in (0, half[1] - tile[1]):
                bottom, right = top + tile[0], left + tile[1]
                crop = x[..., 2 * top:2 * bottom, 2 * left:2 * right]
                fine = self.native(crop)
                mid = self.native4(fine)
                small = self.native8(mid)
                local = self.local_decode(torch.cat((
                    like(small, fine), like(mid, fine), fine,
                    coarse_half[..., top:bottom, left:right], entropy[..., top:bottom, left:right],
                ), dim=1))
                local = self.local_mix(local)
                correction = self.scale_gate(local).sigmoid() * self.correction(local)
                padding = (left, half[1] - right, top, half[0] - bottom)
                stitched = stitched + F.pad(correction * taper, padding)
                support = support + F.pad(taper, padding)
        return base + like(stitched / support, rgb), {'base': base}
