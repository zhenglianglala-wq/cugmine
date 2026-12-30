"""Learn road and shoreline corrections on the validated boundary checkpoint."""
import torch
from torch import nn

from models import layer, like
from 论文返修.CUGmine_冲95计划_20261207.idea_models import BoundaryBandSegmenter


class BoundaryFollowup(nn.Module):
    variant = 'boundary_followup'

    def __init__(self, class_names, checkpoint):
        super().__init__()
        names = class_names['cugmine']
        self.road = names.index('road')
        self.water = names.index('water')
        self.parent = BoundaryBandSegmenter(backbone_name='dinov2')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.parent.load_state_dict(state['model'], strict=True)
        self.parent.requires_grad_(False).eval()
        self.parent_epoch = state['epoch']

        self.projection = layer(48 + len(names) + 1 + len(self.parent.radii), 48, 1)
        self.horizontal = nn.Conv2d(48, 48, (1, 13), padding=(0, 6), groups=48, bias=False)
        self.vertical = nn.Conv2d(48, 48, (13, 1), padding=(6, 0), groups=48, bias=False)
        self.dilated = nn.Conv2d(48, 48, 3, padding=3, dilation=3, groups=48, bias=False)
        self.combine = layer(48 * 4, 48, 1)
        self.up = nn.Sequential(nn.Conv2d(48, 24 * 4, 1), nn.PixelShuffle(2))
        self.native = layer(3, 16)
        self.full = layer(40, 32)
        self.correction = nn.Conv2d(32, 2, 1)
        self.shore_distance = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    @property
    def encoder(self):
        return self.parent.backbone

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def forward(self, rgb, domain, enabled=True):
        if domain != 'cugmine':
            raise ValueError(f'Unexpected domain: {domain}')
        with torch.no_grad():
            fine, region, _ = self.parent.extract_fields(rgb)
            contour = self.parent.contour(fine)
            original = self.parent.classify(fine)
            refined, _, detail = self.parent.apply_idea(rgb, fine, region, original, contour, None)
            baseline = like(refined, rgb)
        if not enabled:
            return baseline, {'base': baseline}

        bands = detail['bands']
        features = self.projection(torch.cat((fine, refined.softmax(1), contour.sigmoid(), *bands), dim=1))
        stripe = self.combine(torch.cat((features, self.horizontal(features),
                                        self.vertical(features), self.dilated(features)), dim=1))
        high = self.full(torch.cat((self.up(stripe), self.native(rgb)), dim=1))
        correction = self.correction(high)
        logits = baseline.clone()
        logits[:, self.road] += correction[:, 0]
        logits[:, self.water] += correction[:, 1]
        return logits, {'base': baseline, 'water_distance': self.shore_distance(high)}
