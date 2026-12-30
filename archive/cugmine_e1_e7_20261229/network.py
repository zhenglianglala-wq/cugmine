from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from models import layer, like

ROOT=Path.home()/'fix_paper_ply'
VSSD=ROOT/'workspace/cug_new5/cug_3090_5models'
NAMES=['grass','forest','building','road','bare','water']

def appearance(rgb):
    # RGB, D65 CIELAB, chromaticity and local luminance contrast
    x=torch.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    m=x.new_tensor([[.4124564,.3575761,.1804375],[.2126729,.7151522,.072175],[.0193339,.119192,.9503041]])
    xyz=F.conv2d(x,m[:,:,None,None])/x.new_tensor([.95047,1,1.08883])[None,:,None,None]
    a,b,c=torch.where(xyz>.008856,xyz.clamp_min(1e-6)**(1/3),7.787*xyz+16/116).chunk(3,1)
    lum=1.16*b-.16
    return torch.cat([rgb,lum,5*(a-b),2*(b-c),rgb/(rgb.sum(1,keepdim=True)+.01),
                      (lum-F.avg_pool2d(lum,5,1,2,count_include_pad=False)).abs()],1)

class Mine(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.vssd=variant in ('E1','E2')
        self.proto=variant in ('E4','E7')
        self.road=variant in ('E5','E7')
        self.generalize=variant in ('E2','E6','E7')
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        if self.vssd:
            from vssd_model import VSSDSegmenter
            from old_config import model
            from mmseg.models.decode_heads import UPerHead,FCNHead
            self.encoder=VSSDSegmenter(NAMES,'vssd_base',VSSD/'weights/backbones/vssd.pth').encoder
            def cfg(key):
                return {k:v for k,v in model[key].items() if k!='type'}
            self.head=UPerHead(**cfg('decode_head'))
            self.aux=FCNHead(**cfg('auxiliary_head'))
            self.head.init_weights()
            self.aux.init_weights()
            return
        from dinov2.hub.backbones import dinov2_vitb14
        self.encoder=dinov2_vitb14(pretrained=False)
        self.encoder.load_state_dict(torch.load(ROOT/'cugmine_region_contour_20261207/weights/dinov2_vitb14_pretrain.pth',map_location='cpu',weights_only=True))
        self.project=nn.ModuleList(layer(768,128,1) for _ in range(4))
        self.pool=nn.ModuleList(nn.Sequential(nn.AdaptiveAvgPool2d(n),layer(128,32,1)) for n in (1,2,4,8))
        self.context=layer(640,192)
        self.hi=nn.Sequential(layer(3,32,3,2),layer(32,32))
        self.mid=nn.Sequential(layer(32,64,3,2),layer(64,64))
        self.decode=nn.Sequential(layer(256,128),layer(128,96))
        self.restore=layer(128,48)
        self.head=nn.Conv2d(48,6,1)
        if self.proto:
            self.key=nn.Sequential(layer(106,64),nn.Conv2d(64,48,1))
            self.centers=nn.Parameter(torch.randn(6,4,48)*.15)
            self.inject=nn.Sequential(layer(54,48,1),nn.Conv2d(48,96,1))
        if self.road:
            self.directions=nn.ModuleList(nn.Conv2d(48,48,k,padding=(k[0]//2,k[1]//2),groups=48)
                                         for k in ((1,15),(15,1),(5,5)))
            self.gate=nn.Conv2d(48,3,1)
            self.residual=nn.Sequential(layer(96,32),nn.Conv2d(32,1,1))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def forward(self,rgb,domain='cugmine',enabled=True):
        assert domain=='cugmine'
        x=(rgb-self.mean)/self.std
        if self.vssd:
            feats=[t.as_subclass(torch.Tensor) for t in self.encoder(x)]
            return like(self.head(feats),rgb).float(),({'aux':like(self.aux(feats),rgb).float()} if self.training else {})
        tokens=self.encoder.get_intermediate_layers(F.interpolate(x,size=tuple(s//16*14 for s in x.shape[-2:]),
                      mode='bilinear',align_corners=False,antialias=True),n=[2,5,8,11],reshape=True)
        maps=[p(t) for p,t in zip(self.project,tokens)]
        ctx=self.context(torch.cat(maps+[like(p(maps[-1]),maps[-1]) for p in self.pool],1))
        hi=self.hi(x)
        mid=self.mid(hi)
        f=self.decode(torch.cat([mid,like(ctx,mid)],1))
        extra={}
        if self.proto and enabled:
            key=F.normalize(self.key(torch.cat([f,appearance(F.avg_pool2d(rgb,4))],1)).float(),dim=1)
            centers=F.normalize(self.centers,dim=-1)
            sim=F.conv2d(key,centers.reshape(24,48,1,1)).float()*12
            votes=sim.unflatten(1,(6,4)).logsumexp(2)
            matched=F.conv2d(sim.softmax(1),centers.reshape(24,48).T[:,:,None,None])
            f=f+.2*self.inject(torch.cat([matched,votes.softmax(1)],1))
            extra.update(votes=votes,diversity=(centers@centers.transpose(1,2)-torch.eye(4,device=x.device)).square().mean())
        fine=self.restore(torch.cat([hi,like(f,hi)],1))
        logits=self.head(fine)
        if self.road and enabled:
            w=self.gate(fine).softmax(1)
            propagated=sum(p(fine)*w[:,i:i+1] for i,p in enumerate(self.directions))
            delta=self.residual(torch.cat([fine,propagated],1))
            logits=torch.cat([logits[:,:3],logits[:,3:4]+delta,logits[:,4:]],1)
        return like(logits,rgb).float(),extra
