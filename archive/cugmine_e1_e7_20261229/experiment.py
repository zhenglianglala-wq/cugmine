import argparse, random, json, os, math, copy
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from network import Mine,NAMES,ROOT
from train import atomic, evaluate, Tiles, segmentation_loss, mean_valid

def splits():
    data=json.loads(Path('splits.json').read_text())
    assert data['class_names']=={'cugmine':NAMES} and set(data['datasets'])=={'cugmine'}
    pairs=data['datasets']['cugmine']
    geo=json.loads(Path('geo.json').read_text())['splits']
    groups={}
    seen=set()
    for name,count in [('train',1289),('val',142),('test',175)]:
        assert len(pairs[name])==len(geo[name])==count
        groups[name]=[]
        for (x,y),info in zip(pairs[name],geo[name]):
            for path,sub in [(x,'img_dir'),(y,'ann_dir')]:
                file=ROOT/path
                assert file.parent==ROOT/'data/cugmine_original'/sub/info['source_split']
                assert file.stem==str(info['id']) and file.is_file()
            groups[name].append(info['geographic_group'])
        assert seen.isdisjoint(groups[name])
        seen.update(groups[name])
    pairs={k:[[str(ROOT/x),str(ROOT/y)] for x,y in rows] for k,rows in pairs.items()}
    return pairs,groups['train']

class Crops:
    def __init__(self,pairs,groups,dg,size):
        self.pairs,self.size,self.dg=pairs,size,dg
        self.groups=groups
        if dg:
            counts=Counter(groups)
            rare=[]
            for _,mask in pairs:
                with Image.open(mask) as im:
                    hist=np.bincount(np.asarray(im).ravel(),minlength=6)
                rare.append(1+.5*(hist[3]>512)+.75*(hist[5]>512)+.5*(min(hist[0],hist[4])>2048))
            self.weights=[w/counts[g]**.65 for g,w in zip(groups,rare)]
    def __len__(self):return len(self.pairs)
    def __getitem__(self,i):
        x,y=self.pairs[i]
        s=self.size
        n=round(s*random.uniform(.5,2))
        with Image.open(x) as im,Image.open(y) as mask:
            im=im.convert('RGB').resize((n,n),Image.Resampling.BICUBIC)
            mask=mask.resize((n,n),Image.Resampling.NEAREST)
        if n<s:
            pad=(s-n)//2
            border=(pad,pad,s-n-pad,s-n-pad)
            im=ImageOps.expand(im,border,fill=(124,116,104))
            mask=ImageOps.expand(mask,border,fill=255)
        a,b=[random.randint(0,max(0,n-s)) for _ in range(2)]
        box=a,b,a+s,b+s
        im,mask=im.crop(box),mask.crop(box)
        for op in (Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.FLIP_TOP_BOTTOM):
            if random.random()<.5:im,mask=im.transpose(op),mask.transpose(op)
        if self.dg:
            j=random.randrange(len(self))
            while self.groups[j]==self.groups[i]:j=random.randrange(len(self))
            with Image.open(self.pairs[j][0]) as donor:
                ref=np.asarray(donor.convert('RGB').resize((64,64)),dtype=np.float32)/255
            stats=np.stack([ref.mean((0,1)),ref.std((0,1))])
        else:stats=np.zeros((2,3),np.float32)
        return torch.from_numpy(np.array(im)).permute(2,0,1),torch.from_numpy(np.array(mask)),stats

def objective(model,teacher,batch,device,epoch):
    rgb,label,stats=[x.to(device) for x in batch]
    rgb=rgb.float()/255
    label=label.long()
    if teacher is not None:
        with torch.no_grad():
            prob=teacher(rgb)[0].softmax(1)
            sd,mu=torch.std_mean(rgb,dim=(2,3),keepdim=True)
            ref_mu,ref_sd=stats[:,:,:,None,None].unbind(1)
            shifted=(rgb-mu)*(ref_sd/sd.clamp_min(.025)).clamp(.5,2)+ref_mu
            rgb=rgb.lerp(shifted,random.uniform(.1,.55)).clamp(0,1)
    logits,aux=model(rgb)
    ce=lambda z,t:F.cross_entropy(z,t,ignore_index=255)
    loss=ce(logits,label)+.4*ce(aux['aux'],label) if model.vssd else segmentation_loss(logits,label)
    if model.proto:
        target=F.interpolate(label[:,None].float(),size=aux['votes'].shape[-2:],mode='nearest')[:,0].long()
        loss=loss+.12*ce(aux['votes'],target)+.02*aux['diversity']
    if model.road:
        p=logits.softmax(1)[:,3]*(label!=255)
        road=(label==3).float()
        loss=loss+.12*(1-(2*(p*road).sum()+1)/(p.sum()+road.sum()+1))
    if teacher is not None:
        kl=F.kl_div(logits.log_softmax(1),prob,reduction='none').sum(1)
        loss=loss+.2*min(epoch/8,1)*mean_valid(kl,(label!=255)&(prob.amax(1)>.8))
    return loss

@torch.no_grad()
def update(teacher,model,step):
    if teacher is None:return
    coef=max(.005,1/(step+1))
    for t,p in zip(teacher.parameters(),model.parameters()):t.lerp_(p,coef)
    for t,p in zip(teacher.buffers(),model.buffers()):t.copy_(p)

def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def run(args):
    smoke=args.smoke
    device=torch.device('cpu' if smoke else 'cuda')
    seed=42
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    pairs,groups=splits()
    model=Mine(args.variant).to(device)
    count=sum(p.numel() for p in model.parameters())
    assert count<100_000_000
    teacher=copy.deepcopy(model).eval().requires_grad_(False) if model.generalize else None
    selected=teacher if teacher is not None else model
    size=128 if smoke else 512
    ds=Crops(pairs['train'],groups,model.generalize,size)
    def loader(split):
        rows=pairs[split][:1] if smoke else pairs[split]
        return {'cugmine':DataLoader(Tiles(rows,'cugmine',NAMES,size),batch_size=1,num_workers=0 if smoke else 2)}
    def score(split,path=None):
        return evaluate(selected,loader(split),{'cugmine':NAMES},device,final_dir=path)
    if smoke:
        loss=objective(model,teacher,next(iter(DataLoader(ds,batch_size=2))),device,1)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        update(teacher,model,1)
        val=score('val')
        assert len(val['domains']['cugmine']['iou'])==6
        print('PASS',args.variant,count,loss.item())
        return
    out=Path('runs')/args.variant
    out.mkdir(exist_ok=True)
    if (out/'final.json').exists():return
    enc=list(model.encoder.parameters())
    head=[p for n,p in model.named_parameters() if not n.startswith('encoder.')]
    rates=[6e-5,6e-5] if model.vssd else [1.5e-5,2e-4]
    opt=torch.optim.AdamW([{'params':enc},{'params':head}],weight_decay=.01)
    max_epochs=80
    patience=10
    atomic(out/'run.json',dict(variant=args.variant,params=count,patience=patience,max_epochs=max_epochs,
        batch_size=2,accumulate=4,seed=seed,rates=rates,ema=model.generalize,proto=model.proto,road=model.road,
        dataset='cugmine',split={k:len(v) for k,v in pairs.items()},resolution=size))
    last=out/'last.pt'
    epoch,step,best,stale,best_epoch=0,0,-1.,0,0
    if last.exists():
        r=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(r['model'])
        if teacher is not None:teacher.load_state_dict(r['teacher'])
        opt.load_state_dict(r['opt'])
        epoch,step,best,stale,best_epoch=r['progress']
        del r
    while epoch<max_epochs and stale<patience:
        epoch+=1
        random.seed(seed+epoch);torch.manual_seed(seed+epoch)
        sampler=WeightedRandomSampler(ds.weights,len(ds),replacement=True) if model.generalize else None
        batches=DataLoader(ds,batch_size=2,shuffle=sampler is None,sampler=sampler,num_workers=3,pin_memory=True,drop_last=True)
        total_steps=max_epochs*math.ceil(len(batches)/4)
        warm=500 if model.vssd else 250
        model.train()
        opt.zero_grad(set_to_none=True)
        total=0.
        for i,batch in enumerate(batches):
            scale=min((step+1)/warm,(total_steps-step)/(total_steps-warm))
            for g,lr in zip(opt.param_groups,rates):g['lr']=lr*scale
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=objective(model,teacher,batch,device,epoch)
            (loss/min(4,len(batches)-i//4*4)).backward()
            if (i+1)%4==0 or i+1==len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True)
                step+=1
                update(teacher,model,step)
            total+=loss.detach().item()
            if i%100==0:print(args.variant,epoch,i,total/(i+1))
        validation=score('val')
        metric=validation['equal_domain_mean_miou']
        assert math.isfinite(metric)
        if metric>best:
            best,best_epoch,stale=metric,epoch,0
            save(out/'best.pt',dict(model=selected.state_dict(),epoch=epoch,validation=validation))
        else:stale+=1
        row=dict(epoch=epoch,validation=validation,best_epoch=best_epoch,stale=stale,loss=total/len(batches))
        save(last,dict(model=model.state_dict(),teacher=teacher.state_dict() if teacher is not None else None,
                       opt=opt.state_dict(),progress=(epoch,step,best,stale,best_epoch)))
        atomic(out/'latest.json',row)
        with (out/'epochs.jsonl').open('a') as f:print(json.dumps(row),file=f)
        print('val',metric,'best',best,'stale',stale)
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    selected.load_state_dict(checkpoint['model'])
    atomic(out/'final.json',dict(variant=args.variant,params=count,best_epoch=checkpoint['epoch'],last_epoch=epoch,
        stop_reason='early_stopping' if stale>=patience else 'max_epochs',validation=checkpoint['validation'],
        test=score('test',out/'previews')))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('variant',choices=['E'+str(i) for i in range(1,8)])
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())
