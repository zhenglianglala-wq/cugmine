"""Shared-backbone native-label segmentation and color/topology variants."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def layer(inputs, outputs, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, stride=stride,
                                   padding=kernel//2, bias=False),
                         nn.GroupNorm(8, outputs), nn.GELU())


def like(x, reference):
    return F.interpolate(x,size=reference.shape[-2:],mode='bilinear',align_corners=False)


def color_views(rgb):
    r,g,b = rgb.split(1, dim=1)
    brightness = .2126*r + .7152*g + .0722*b
    total = r+g+b+.08
    contrast = (.5 + torch.cat((2*g-r-b, b-r, g-r), dim=1) / total).clamp(0,1)
    normalized = (rgb * .46 / (brightness+.12)).clamp(0,1)
    # The same green source channel appears red and blue in different
    # views. The paired classifiers retain the native semantic IDs.
    red_view = rgb[:, [1, 2, 0]].clamp_min(.001).sqrt()
    blue_view = normalized[:, [2, 0, 1]]
    return rgb, red_view, blue_view, contrast


def coverage_votes(probabilities, quota=3):
    """A class keeps its ID as recoloring changes the displayed palette."""
    classes = probabilities.shape[2]
    choice = F.one_hot(probabilities.argmax(dim=2),classes).permute(0,1,4,2,3)
    votes = choice.sum(0)
    return (votes >= quota).any(1,keepdim=True), votes


class MultiDomainModel(nn.Module):
    def __init__(self, class_names, variant, initialize=None):
        super().__init__()
        self.variant = variant
        self.is_convnext = variant == 'topology_convnext'
        if self.is_convnext:
            from torchvision.models import convnext_small
            encoder = convnext_small(weights=None)
            if initialize:
                encoder.load_state_dict(torch.load(initialize,map_location='cpu',weights_only=True))
            self.encoder = encoder.features
            self.region = layer(384+768,96,1)
        else:
            from dinov2.hub.backbones import dinov2_vitb14
            self.encoder = dinov2_vitb14(pretrained=False)
            if initialize:
                self.encoder.load_state_dict(torch.load(initialize,map_location='cpu',weights_only=True))
            self.region = layer(1536,96,1)

        self.local2 = nn.Sequential(nn.PixelUnshuffle(2),layer(12,40),layer(40,40))
        self.local4 = layer(40,64,3,2)
        self.merge = layer(160,64)
        self.detail = layer(104,48)
        self.head = nn.ModuleDict({d:nn.Conv2d(48,len(names),1) for d,names in class_names.items()})
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
        if variant=='color_consensus':
            self.color = nn.Sequential(layer(3,24,3,2),layer(24,32,3,2),layer(32,32))
            self.color_head = nn.ModuleDict({d:nn.Conv2d(32,len(names),1) for d,names in class_names.items()})
            self.uncertain = layer(48+32+1,48)
            self.disagreement_head = nn.ModuleDict({d:nn.Conv2d(48,len(names),1) for d,names in class_names.items()})
        if variant.startswith('topology'):
            self.horizontal = nn.Conv2d(48,48,(1,13),padding=(0,6),groups=48,bias=False)
            self.vertical = nn.Conv2d(48,48,(13,1),padding=(6,0),groups=48,bias=False)
            self.dilated = nn.Conv2d(48,48,3,padding=3,dilation=3,groups=48,bias=False)
            self.geometry = layer(48*4,48,1)
            self.from_rgb = layer(3,16)
            self.to_full = nn.Sequential(nn.Conv2d(48,24*4,1),nn.PixelShuffle(2))
            self.full = layer(40,32)
            self.correct = nn.ModuleDict({d:nn.Conv2d(32,len(names),1) for d,names in class_names.items()})
            self.water_distance = nn.ModuleDict({d:nn.Conv2d(32,1,1) for d,names in class_names.items() if 'water' in names})

    def forward(self, rgb, domain, enabled=True):
        x = (rgb-self.mean)/self.std
        if self.is_convnext:
            pyramid = []
            for i, block in enumerate(self.encoder):
                x = block(x)
                if i in (5,7):
                    pyramid.append(x)
            deep = self.region(torch.cat((pyramid[0],like(pyramid[1],pyramid[0])),dim=1))
            x = (rgb-self.mean)/self.std
        else:
            target = tuple(s//16*14 for s in x.shape[-2:])
            tokens = self.encoder.get_intermediate_layers(F.interpolate(x,size=target,mode='bilinear',
                        align_corners=False,antialias=True),n=[5,11],reshape=True)
            deep = self.region(torch.cat(tokens,dim=1))
        half = self.local2(x)
        quarter = self.local4(half)
        fused = self.merge(torch.cat((quarter,like(deep,quarter)),dim=1))
        fine = self.detail(torch.cat((half,like(fused,half)),dim=1))
        base_logits = like(self.head[domain](fine),rgb)
        if not enabled or self.variant=='baseline':
            return base_logits, {'base':base_logits}

        if self.variant=='color_consensus':
            views = color_views(rgb)
            features = self.color(torch.cat(views,dim=0))
            votes = self.color_head[domain](features)
            v,b,k = len(views),rgb.shape[0],votes.shape[1]
            probabilities = votes.float().softmax(1).reshape(v,b,k,*votes.shape[-2:])
            stable, count = coverage_votes(probabilities)
            fused_probs = probabilities.clamp_min(1e-5).log().mean(0)
            disagreement = 1 - count.amax(1,keepdim=True).to(fine.dtype)/v
            pooled_local = features.reshape(v,b,*features.shape[1:]).mean(0)
            fix = self.uncertain(torch.cat((fine,like(pooled_local,fine),like(disagreement,fine)),dim=1))
            fix = self.disagreement_head[domain](fix)
            consensus = like(fused_probs - fused_probs.mean(1,keepdim=True),rgb)
            gate = like(stable.float(),rgb)
            logits = base_logits.float() + .65*gate*consensus + .65*(1-gate)*like(fix,rgb)
            return logits, {'base':base_logits, 'views':votes, 'probabilities':probabilities,
                            'stable':stable, 'vote_count':count}

        field = self.geometry(torch.cat((fine,self.horizontal(fine),self.vertical(fine),
                                         self.dilated(fine)),dim=1))
        fine_detail = self.full(torch.cat((self.to_full(field),self.from_rgb(x)),dim=1))
        correction = self.correct[domain](fine_detail)
        result = {'base':base_logits}
        if domain in self.water_distance:
            result['water_distance'] = self.water_distance[domain](fine_detail)
        return base_logits + correction, result
