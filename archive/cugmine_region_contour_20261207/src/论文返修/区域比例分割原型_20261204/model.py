"""RGB land-cover segmentation with overlapping regional class proportions.

Requires PyTorch and the official facebookresearch/dinov3 Python package.
Running this file checks the math and model on CPU with random weights.
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dinov3.hub.backbones import dinov3_convnext_tiny


@dataclass(frozen=True)
class RegionGrid:
    size: int
    offset: int = 0

    @property
    def padding(self):
        return (self.offset,) * 4

    def mean(self, values):
        padded = F.pad(values, self.padding) if self.offset else values
        return F.avg_pool2d(padded, self.size, stride=self.size)

    def broadcast(self, values, height, width):
        expanded = values.repeat_interleave(self.size, -2).repeat_interleave(self.size, -1)
        start = self.offset
        return expanded[..., start:start + height, start:start + width]


def local_logit_correction(scores, targets, grids, rounds=2, step=0.6):
    """Nudge local class averages toward regional predictions on both grids."""
    height, width = scores.shape[-2:]
    scores = scores.float()
    support = scores.new_ones((1, 1, height, width))
    normalizers = [grid.mean(support) for grid in grids]
    for _ in range(rounds):
        for grid, target, area in zip(grids, targets, normalizers):
            current = grid.mean(scores.softmax(dim=1)) / area
            update = step * (target.clamp_min(1e-6).log() - current.clamp_min(1e-6).log())
            scores = scores + grid.broadcast(update, height, width)
    return scores


def class_proportion_loss(predictions, labels, ignore_index=255):
    """Cross-entropy to the class proportions of non-ignored label pixels."""
    classes = predictions[0].shape[1]
    valid = labels != ignore_index
    safe = labels.masked_fill(~valid, 0)
    pixels = F.one_hot(safe.long(), classes).permute(0, 3, 1, 2).float()
    pixels = pixels * valid[:, None]
    loss = pixels.new_zeros(())
    for grid, logits in zip((RegionGrid(16), RegionGrid(16, 8)), predictions):
        mass = grid.mean(pixels)
        log_probability = logits.float().log_softmax(dim=1)
        loss = loss - (mass * log_probability).sum() / mass.sum().clamp_min(1)
    return loss / 2


def resize(feature, reference):
    return F.interpolate(feature, size=reference.shape[-2:], mode='bilinear', align_corners=False)


def pointwise(input_channels, width):
    return nn.Sequential(nn.Conv2d(input_channels, width, 1, bias=False),
                         nn.GroupNorm(8, width), nn.GELU())


def local_convolution(width, kernel):
    return nn.Sequential(nn.Conv2d(width, width, kernel, groups=width, padding=kernel // 2, bias=False),
                         pointwise(width, width))


class RegionProportionSegmenter(nn.Module):
    """One pretrained encoder, one dense mask output, and a local composition predictor."""

    def __init__(self, classes=6, weights=None):
        super().__init__()
        self.backbone = (dinov3_convnext_tiny(pretrained=False) if weights is None
                         else dinov3_convnext_tiny(weights=weights))
        self.projections = nn.ModuleList(pointwise(channels, 96) for channels in (96, 192, 384, 768))
        self.context = local_convolution(96, 5)
        self.area_predictor = nn.Conv2d(96, classes, 1)
        self.detail = nn.ModuleList((local_convolution(96, 3), local_convolution(96, 3)))
        self.subpixel = nn.Sequential(nn.Conv2d(96, 32 * 4, 1), nn.PixelShuffle(2))
        self.rgb_detail = nn.Sequential(nn.PixelUnshuffle(2), pointwise(12, 16), local_convolution(16, 3))
        self.pixel_predictor = nn.Sequential(pointwise(48, 48), local_convolution(48, 3),
                                             nn.Conv2d(48, classes, 1))
        self.register_buffer('mean', torch.tensor((.485, .456, .406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor((.229, .224, .225)).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb, *, redistribute=True):
        # CUGmine training and evaluation images use dimensions divisible by 32.
        if rgb.shape[-2] % 32 or rgb.shape[-1] % 32:
            raise ValueError('Image height and width must be divisible by 32.')
        normalized = (rgb - self.mean) / self.std
        pyramid = self.backbone.get_intermediate_layers(normalized, n=4, reshape=True)
        p4, p8, p16, p32 = [project(level) for project, level in zip(self.projections, pyramid)]
        context = self.context(p16 + resize(p32, p16))
        shifted_context = F.avg_pool2d(F.pad(context, (1, 1, 1, 1), mode='replicate'), 2, stride=1)
        area_logits = (self.area_predictor(context), self.area_predictor(shifted_context))
        mid = self.detail[0](p8 + resize(context, p8))
        fine = self.detail[1](p4 + resize(mid, p4))
        fine_logits = self.pixel_predictor(torch.cat((self.subpixel(fine), self.rgb_detail(normalized)), dim=1))
        if redistribute:
            targets = [level.float().softmax(dim=1) for level in area_logits]
            fine_logits = local_logit_correction(fine_logits, targets, (RegionGrid(8), RegionGrid(8, 4)))
        return resize(fine_logits, rgb), area_logits


def smoke_test():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    grid = RegionGrid(8)
    scores = torch.zeros(1, 2, 8, 8)
    scores[:, 1, 2:4, 2:4] = 1.0
    target = torch.tensor([[[[.94]], [[.06]]]])
    adjusted = local_logit_correction(scores, (target,), (grid,), rounds=4)
    before = grid.mean(scores.softmax(dim=1))[0, 1, 0, 0]
    after = grid.mean(adjusted.softmax(dim=1))[0, 1, 0, 0]
    assert (after - .06).abs() < (before - .06).abs()
    assert adjusted.softmax(dim=1)[0, 1, 2, 2] > adjusted.softmax(dim=1)[0, 1, 0, 0]
    print(f'Toy cell minority fraction {before:.4f} -> {after:.4f}, target 0.06')

    # Both overlapping grids should move toward feasible target distributions.
    grids = (RegionGrid(8), RegionGrid(8, 4))
    synthetic = torch.randn(1, 3, 16, 16)
    truth = torch.zeros_like(synthetic)
    truth[:, 0, :, :8] = 1
    truth[:, 1, :, 8:] = 1
    truth[:, 2, 7:9, :] = 2
    target_pixels = truth.softmax(dim=1)
    support = synthetic.new_ones(1, 1, 16, 16)
    proportions = [g.mean(target_pixels) / g.mean(support) for g in grids]
    result = local_logit_correction(synthetic, proportions, grids)
    for g, p in zip(grids, proportions):
        before = (g.mean(synthetic.softmax(dim=1)) / g.mean(support) - p).abs().mean()
        after = (g.mean(result.softmax(dim=1)) / g.mean(support) - p).abs().mean()
        assert after < before
        print(f'Grid offset {g.offset}, mean absolute proportion error {before:.4f} -> {after:.4f}')

    model = RegionProportionSegmenter().eval()
    count = lambda module: sum(parameter.numel() for parameter in module.parameters())
    print('parameters', count(model), 'encoder', count(model.backbone))
    assert count(model) < 32_000_000
    with torch.inference_mode():
        for height, width in ((512, 512), (256, 256)):
            mask, histograms = model(torch.rand(1, 3, height, width))
            assert mask.shape == (1, 6, height, width) and mask.isfinite().all()
            assert histograms[0].shape[-2:] == (height // 16, width // 16)
            assert histograms[1].shape[-2:] == (height // 16 + 1, width // 16 + 1)
            print('CPU forward', mask.shape, [hist.shape for hist in histograms])
    model.train()
    scores, histograms = model(torch.rand(1, 3, 128, 128))
    labels = torch.randint(0, 6, (1, 128, 128))
    labels[:, :8] = 255
    area_loss = class_proportion_loss(histograms, labels)
    loss = F.cross_entropy(scores, labels, ignore_index=255) + .25 * area_loss
    loss.backward()
    assert model.area_predictor.weight.grad is not None and model.area_predictor.weight.grad.isfinite().all()
    assert model.pixel_predictor[-1].weight.grad is not None and model.pixel_predictor[-1].weight.grad.isfinite().all()
    print('CPU gradients reach both predictions')


if __name__ == '__main__':
    smoke_test()
