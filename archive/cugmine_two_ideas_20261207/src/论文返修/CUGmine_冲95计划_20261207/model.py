"""Single-backbone CUGmine architecture for joint regional and contour decoding.

Run from the workspace with:
    python -m 论文返修.CUGmine_冲95计划_20261207.model
The CPU smoke check uses random weights. Set weights to the official
DINOv3 ViT-B/16 checkpoint path when training.
"""
import torch
from torch import nn
from torch.nn import functional as F

from dinov3.hub.backbones import dinov3_vitb16
from 论文返修.区域比例分割原型_20261204.model import (
    RegionGrid,
    class_proportion_loss,
    local_convolution,
    pointwise,
    resize,
)


CLASSES = ('grass', 'forest', 'building', 'road', 'bare_land', 'water')

def downsample(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                         nn.GroupNorm(8, outputs), nn.GELU())


def apply_region_correction(logits, proportions, boundary_logits, rounds=2):
    grids = (RegionGrid(8), RegionGrid(8, 4))
    height, width = logits.shape[-2:]
    logits = logits.float()
    # Strong contour evidence keeps the detail prediction in control locally.
    influence = 1.0 - 0.8 * boundary_logits.float().sigmoid()
    support = logits.new_ones((1, 1, height, width))
    cell_sizes = [grid.mean(support) for grid in grids]
    expected_log_mean = [p.float().log_softmax(dim=1) for p in proportions]
    for _ in range(rounds):
        for grid, area, target in zip(grids, cell_sizes, expected_log_mean):
            observed = (grid.mean(logits.softmax(dim=1)) / area).clamp_min(1e-6).log()
            delta = grid.broadcast(target - observed, height, width)
            logits = logits + 0.6 * influence * delta
    return logits


class CUGRegionContourSegmenter(nn.Module):
    def __init__(self, classes=6, weights=None, backbone_name='dinov3'):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == 'dinov2':
            from dinov2.hub.backbones import dinov2_vitb14
            self.backbone = dinov2_vitb14(pretrained=False)
            if weights is not None:
                self.backbone.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        elif backbone_name == 'dinov3':
            self.backbone = (dinov3_vitb16(pretrained=False) if weights is None
                             else dinov3_vitb16(weights=weights))
        else:
            raise ValueError(f'Unknown backbone: {backbone_name}')
        self.taps = nn.ModuleList(pointwise(768, 128) for _ in range(4))
        self.semantic = nn.Sequential(pointwise(512, 128), local_convolution(128, 5))
        self.detail2 = nn.Sequential(nn.PixelUnshuffle(2), pointwise(12, 48), local_convolution(48, 3))
        self.detail4 = downsample(48, 96)
        self.detail8 = downsample(96, 128)
        self.refine8 = local_convolution(128, 3)
        self.refine4 = nn.Sequential(pointwise(128, 96), local_convolution(96, 3))
        self.refine2 = nn.Sequential(pointwise(96, 48), local_convolution(48, 3))
        self.classify = nn.Conv2d(48, classes, 1)
        self.contour = nn.Conv2d(48, 1, 1)
        self.area = nn.Conv2d(128, classes, 1)
        self.register_buffer('mean', torch.tensor((.485, .456, .406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor((.229, .224, .225)).view(1, 3, 1, 1), persistent=False)

    def extract_fields(self, rgb):
        if any(size % 16 for size in rgb.shape[-2:]):
            raise ValueError('Image height and width must be divisible by 16.')
        x = (rgb - self.mean) / self.std
        encoder_input = x
        if self.backbone_name == 'dinov2':
            # Preserve one semantic token per 16x16 region in the native RGB grid.
            size = tuple(dimension // 16 * 14 for dimension in x.shape[-2:])
            encoder_input = F.interpolate(x, size=size, mode='bilinear',
                                          align_corners=False, antialias=True)
        encoded = self.backbone.get_intermediate_layers(encoder_input, n=[2, 5, 8, 11], reshape=True)
        region = self.semantic(torch.cat([tap(feature) for tap, feature in zip(self.taps, encoded)], dim=1))
        shifted_region = F.avg_pool2d(F.pad(region, (1, 1, 1, 1), mode='replicate'), 2, stride=1)
        area_logits = (self.area(region), self.area(shifted_region))
        low = self.detail2(x)
        middle = self.detail4(low)
        high = self.detail8(middle)
        fused8 = self.refine8(high + resize(region, high))
        fused4 = middle + resize(self.refine4(fused8), middle)
        fused2 = low + resize(self.refine2(fused4), low)
        return fused2, region, area_logits

    def forward(self, rgb, *, redistribute=True):
        fine, _, area_logits = self.extract_fields(rgb)
        contour = self.contour(fine)
        scores = self.classify(fine)
        if redistribute:
            scores = apply_region_correction(scores, area_logits, contour)
        return resize(scores, rgb), area_logits, resize(contour, rgb)


def contour_loss(logits, labels, ignore=255):
    valid = labels != ignore
    vertical = valid[:, :-1] & valid[:, 1:] & (labels[:, :-1] != labels[:, 1:])
    horizontal = valid[:, :, :-1] & valid[:, :, 1:] & (labels[:, :, :-1] != labels[:, :, 1:])
    edge = (F.pad(vertical, (0, 0, 0, 1)) | F.pad(vertical, (0, 0, 1, 0)) |
            F.pad(horizontal, (0, 1, 0, 0)) | F.pad(horizontal, (1, 0, 0, 0)))
    loss = F.binary_cross_entropy_with_logits(logits[:, 0], edge.to(logits.dtype), reduction='none')
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def smoke_test():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = CUGRegionContourSegmenter().eval()
    count = sum(p.numel() for p in model.parameters())
    print('total parameters:', count, flush=True)
    assert count < 100_000_000
    with torch.inference_mode():
        image = torch.rand(1, 3, 512, 512)
        scores, proportions, contour = model(image)
        assert scores.shape == (1, 6, 512, 512)
        assert [p.shape[-2:] for p in proportions] == [(32, 32), (33, 33)]
        assert contour.shape == (1, 1, 512, 512)
        assert all(t.isfinite().all() for t in (scores, contour, *proportions))
        print('512x512 CPU forward passed', flush=True)
    model.train()
    scores, proportions, contour = model(torch.rand(1, 3, 128, 128))
    labels = torch.randint(0, 6, (1, 128, 128))
    labels[:, :4] = 255
    loss = (F.cross_entropy(scores, labels, ignore_index=255)
            + 0.2 * class_proportion_loss(proportions, labels)
            + 0.1 * contour_loss(contour, labels))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in
               (model.area.weight, model.contour.weight, model.classify.weight))
    print('CPU backward passed', flush=True)


if __name__ == '__main__':
    smoke_test()
