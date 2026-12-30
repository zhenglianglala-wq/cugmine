"""Train native dataset heads with a shared encoder and held-out evaluation."""
import argparse
import json
import math
import os
from pathlib import Path
import random

from PIL import Image, ImageEnhance
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from models import MultiDomainModel, color_views

IGNORE = 255


class Tiles(Dataset):
    def __init__(self, pairs, domain, names, size, training=False, shape_target=False):
        self.pairs, self.domain, self.names = pairs, domain, names
        self.size, self.training, self.shape_target = size, training, shape_target

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as im, Image.open(mask_path) as mask:
            image = im.convert('RGB')
            truth = np.asarray(mask, dtype=np.uint8).copy()
        if truth.ndim!=2 or image.size!=truth.shape[::-1]:
            raise ValueError(f'Misaligned image and mask: {image_path}, {mask_path}')
        if self.domain=='vaihingen':
            known = (truth>0)&(truth<=5)
            truth = np.where(known,truth-1,IGNORE).astype(np.uint8)
        if ((truth>=len(self.names))&(truth!=IGNORE)).any():
            raise ValueError(f'Unexpected class in {mask_path}')
        image = image.resize((self.size,self.size),Image.Resampling.BILINEAR)
        if self.training:
            mask = Image.fromarray(truth).resize(image.size,Image.Resampling.NEAREST)
            for transform in (Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.FLIP_TOP_BOTTOM,Image.Transpose.TRANSPOSE):
                if random.random()<.5:
                    image,mask=image.transpose(transform),mask.transpose(transform)
            for augment in (ImageEnhance.Brightness,ImageEnhance.Contrast,ImageEnhance.Color):
                if random.random()<.55:
                    image=augment(image).enhance(random.uniform(.75,1.25))
            truth=np.array(mask)
        target = np.empty(0,dtype=np.float32)
        if self.shape_target and 'water' in self.names:
            water = truth==self.names.index('water')
            if water.any() and not water.all():
                target = ((ndi.distance_transform_edt(water)-ndi.distance_transform_edt(~water))/12).clip(-1,1).astype(np.float32)
            else:
                target = np.full(truth.shape,1 if water.all() else -1,dtype=np.float32)
        return torch.from_numpy(np.array(image)).permute(2,0,1),torch.from_numpy(truth),torch.from_numpy(target)


class GeometryTiles(Tiles):
    def __getitem__(self, index):
        from vssd_model import road_targets
        rgb, truth, water = super().__getitem__(index)
        road = torch.from_numpy(road_targets(truth.numpy()))
        return rgb, truth, {'water': water, 'road': road}


def mean_valid(x, mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


def segmentation_loss(logits, label, weights=None):
    logits=logits.float()
    valid=label!=IGNORE
    cross_entropy=F.cross_entropy(logits,label,ignore_index=IGNORE,weight=weights,reduction='none')
    active=F.one_hot(label.masked_fill(~valid,0),logits.shape[1]).permute(0,3,1,2)*valid[:,None]
    p=logits.softmax(1)*valid[:,None]
    actual=active.sum((0,2,3))
    dice=(2*(p*active).sum((0,2,3))+1)/(p.sum((0,2,3))+actual+1)
    return mean_valid(cross_entropy,valid)+.5*mean_valid(1-dice,actual>0)


def skeleton(probability, iterations=5):
    def erode(x):
        return torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),-F.max_pool2d(-x,(1,3),1,(0,1)))
    def opening(x):
        return F.max_pool2d(erode(x),3,1,1)
    result=F.relu(probability-opening(probability))
    for _ in range(iterations):
        probability=erode(probability)
        delta=F.relu(probability-opening(probability))
        result=result+F.relu(delta-result*delta)
    return result


def topology_loss(prediction,label,road_index):
    valid=(label!=IGNORE)[:,None]
    target=(label[:,None]==road_index).float()
    prediction=F.avg_pool2d(prediction[:,road_index:road_index+1].float()*valid,2)
    target=F.max_pool2d(target,2)
    axes=(1,2,3)
    pred_spine, target_spine=skeleton(prediction),skeleton(target)
    precision=((pred_spine*target).sum(axes)+1)/(pred_spine.sum(axes)+1)
    recall=((target_spine*prediction).sum(axes)+1)/(target_spine.sum(axes)+1)
    return mean_valid(1-(2*precision*recall)/(precision+recall).clamp_min(1e-6),target.sum(axes)>0)


def train_loss(model, domain, rgb, truth, distance, names):
    logits,aux=model(rgb,domain)
    loss=segmentation_loss(logits,truth)
    if model.variant in ('baseline','vssd_base'):
        return loss
    if model.variant.startswith('vssd_'):
        from vssd_model import auxiliary_loss
        return loss+.18*segmentation_loss(aux['base'],truth)+auxiliary_loss(aux,truth,distance)
    if model.variant!='boundary_followup':
        loss=loss+.25*segmentation_loss(aux['base'],truth)
    if 'query_diversity' in aux:
        loss=loss+.015*aux['query_diversity']
    if model.variant=='color_consensus':
        view_logits=aux['views'].float()
        repeated=truth.repeat(len(view_logits)//len(truth),1,1)
        loss=loss+.35*segmentation_loss(F.interpolate(view_logits,size=truth.shape[-2:],mode='bilinear',
                                                        align_corners=False),repeated)
        p=aux['probabilities']
        average=p.detach().mean(0).clamp_min(1e-6)
        agreement=(average*p.clamp_min(1e-6).log().neg()).sum(2).mean(0)
        valid=F.interpolate((truth!=IGNORE)[:,None].float(),size=agreement.shape[-2:],mode='nearest')[:,0].bool()
        return loss+.08*mean_valid(agreement,valid)
    if 'road' in names:
        loss=loss+.22*topology_loss(logits.float().softmax(1),truth,names.index('road'))
    if 'water_distance' in aux:
        sdf=aux['water_distance'][:,0].float().tanh()
        valid=truth!=IGNORE
        loss=loss+.15*mean_valid(F.smooth_l1_loss(sdf,distance,reduction='none'),valid)
    return loss


def road_water_counts(reference,prediction,names,totals):
    if 'road' in names:
        road=names.index('road')
        binary=reference==road
        center=skeletonize(binary)&(ndi.distance_transform_edt(binary)<=4.5)
        pred=(prediction==road)&(reference!=IGNORE)
        near=(ndi.distance_transform_edt(~pred)<=2) if pred.any() else pred
        totals['narrow_road_total']+=int(center.sum())
        totals['narrow_road_hit']+=int((center&near).sum())
        components,_=ndi.label(binary,np.ones((3,3),bool))
        for index,box in enumerate(ndi.find_objects(components),1):
            component=components[box]==index
            spine=component&center[box]
            if spine.sum()<8:
                continue
            hit,_=ndi.label(component&pred[box],np.ones((3,3),bool))
            totals['road_component_pixels']+=int(component.sum())
            totals['road_largest_fragment_pixels']+=int(np.bincount(hit.ravel())[1:].max(initial=0))
    if 'water' in names:
        water=names.index('water')
        binary=reference==water
        if binary.any():
            shore=(~binary)&(reference!=IGNORE)&(ndi.distance_transform_edt(~binary)<=8)
            totals['shore_nonwater_pixels']+=int(shore.sum())
            totals['shore_false_water']+=int(((prediction==water)&shore).sum())


def report(matrix, names):
    matrix=matrix.double().cpu()
    diagonal=matrix.diag()
    union=matrix.sum(0)+matrix.sum(1)-diagonal
    iou=diagonal/union.clamp_min(1)
    row={'miou':iou[union>0].mean().item(),'oa':(diagonal.sum()/matrix.sum()).item(),
         'iou':{name:float(v) if active else None for name,v,active in zip(names,iou,union>0)},
         'confusion':matrix.long().tolist()}
    green = next((name for name in ('grass','low_vegetation') if name in names), None)
    bare = next((name for name in ('bare','barren') if name in names), None)
    major_pairs=[(green,bare)] if green is not None and bare is not None else []
    if 'grass' in names and 'forest' in names:
        major_pairs.append(('grass','forest'))
    for first,second in major_pairs:
        for start,end in ((first,second),(second,first)):
            i,j=names.index(start),names.index(end)
            count=int(matrix[i].sum())
            row[f'{start}_to_{end}']={'pixels':int(matrix[i,j]),'rate':float(matrix[i,j]/count) if count else None}
    return row


def export_example(path,rgb,ref,pred,aux):
    path.mkdir(parents=True,exist_ok=True)
    rgb_image=(rgb[0].float().cpu().permute(1,2,0).numpy()*255).clip(0,255).astype(np.uint8)
    Image.fromarray(rgb_image).save(path/'original.png')
    Image.fromarray(ref.cpu().numpy().astype(np.uint8)).save(path/'label_ids.png')
    Image.fromarray(pred.cpu().numpy().astype(np.uint8)).save(path/'prediction_ids.png')
    palettes=(np.array([[45,150,220],[230,210,71],[205,90,177],[88,195,157],[218,127,60],[121,103,188],[125,125,125]],dtype=np.uint8),
              np.array([[213,52,58],[46,175,98],[236,185,67],[88,100,230],[208,111,167],[76,176,190],[125,125,125]],dtype=np.uint8))
    lookup=np.zeros((256,3),dtype=np.uint8)
    lookup[:len(palettes[0])]=palettes[0]
    Image.fromarray(lookup[ref.cpu().numpy()]).save(path/'label.png')
    Image.fromarray(lookup[pred.cpu().numpy()]).save(path/'prediction.png')
    if 'color_before_logits' in aux:
        before_logits=F.interpolate(aux['color_before_logits'].float(),size=ref.shape,
                                    mode='bilinear',align_corners=False)
        before=before_logits.argmax(1)[0].cpu().numpy()
        Image.fromarray(lookup[before]).save(path/'color_before.png')
        gate=aux['color_gate_logits'].float().sigmoid()
        gate=F.interpolate(gate,size=ref.shape,mode='bilinear',align_corners=False)[0,0]
        Image.fromarray((gate.cpu().numpy()*255).astype(np.uint8)).save(path/'color_reliability.png')
        Image.fromarray((before!=pred.cpu().numpy()).astype(np.uint8)*255).save(path/'color_changed_pixels.png')
    if 'vote_count' in aux:
        probabilities=aux['probabilities']
        for i,(tint,scores) in enumerate(zip(color_views(rgb),probabilities)):
            recolored=(tint[0].float().cpu().permute(1,2,0).numpy()*255).clip(0,255).astype(np.uint8)
            Image.fromarray(recolored).save(path/f'recolored_{i+1}.png')
            category=scores[0].argmax(0).cpu().numpy()
            Image.fromarray(palettes[i%2][category]).save(path/f'view_classes_{i+1}.png')
        stable=aux['stable'][0,0].cpu().numpy()
        Image.fromarray(np.uint8(stable)*255).save(path/'three_of_four_consensus.png')
        consensus=aux['vote_count'][0].argmax(0).cpu().numpy()
        Image.fromarray(lookup[np.where(stable,consensus,255)]).save(path/'consensus_classes.png')


@torch.inference_mode()
def evaluate(model, loaders, class_names, device, enabled=True, final_dir=None, *, color_enabled=None):
    model.eval()
    results={}
    for domain,loader in loaders.items():
        names=class_names[domain]
        classes=len(names)
        matrix=torch.zeros((classes,classes),device=device,dtype=torch.long)
        ranked=[]
        totals=dict(narrow_road_total=0,narrow_road_hit=0,road_component_pixels=0,
                    road_largest_fragment_pixels=0,shore_false_water=0,shore_nonwater_pixels=0)
        for i,(rgb,label,_) in enumerate(loader):
            rgb=rgb.to(device,non_blocking=True).float()/255
            label=label.to(device,non_blocking=True).long()
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                settings={'enabled':enabled}
                if color_enabled is not None:
                    settings['color_enabled']=color_enabled
                score,aux=model(rgb,domain,**settings)
            score=F.interpolate(score.float(),size=label.shape[-2:],mode='bilinear',align_corners=False)
            predicted=score.argmax(1)
            valid=label!=IGNORE
            index=label[valid]*classes+predicted[valid]
            matrix+=torch.bincount(index,minlength=classes**2).reshape_as(matrix)
            if final_dir is not None:
                gt, pd=label[0].cpu().numpy(),predicted[0].cpu().numpy()
                road_water_counts(gt,pd,names,totals)
                wrong=(predicted!=label)&valid
                confident=(score.softmax(1).amax(1)>=.9)&wrong
                ranked.append({'id':Path(loader.dataset.pairs[i][0]).stem,
                               'pixels':int(confident.sum().item()),
                               'fraction':float(confident.sum().item()/max(1,int(valid.sum().item())))})
                if i<2 and (enabled or model.variant=='boundary_followup'):
                    export_example(final_dir/domain/f'example_{i+1}',rgb,label[0],predicted[0],aux)
        row=report(matrix,names)
        if final_dir is not None:
            for name,hits,denom in (
                ('narrow_road_recall','narrow_road_hit','narrow_road_total'),
                ('road_largest_fragment_fraction','road_largest_fragment_pixels','road_component_pixels'),
                ('shore_false_water_rate','shore_false_water','shore_nonwater_pixels'),
            ):
                totals[name]=totals[hits]/totals[denom] if totals[denom] else None
            row['geometry']=totals
            row['manual_label_review_candidates']=sorted(ranked,key=lambda x:-x['fraction'])[:12]
        results[domain]=row
    return {'equal_domain_mean_miou':sum(d['miou'] for d in results.values())/len(results),'domains':results}


def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    os.replace(tmp,path)


def per_epoch_indices(length,count,epoch,seed):
    start=(epoch-1)*count
    result=[]
    while len(result)<count:
        cycle,offset=divmod(start,length)
        indices=np.random.default_rng(seed+cycle).permutation(length)
        take=min(count-len(result),length-offset)
        result.extend(indices[offset:offset+take].tolist())
        start+=take
    return result


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device=torch.device(args.device)
    if device.type=='cpu':
        torch.set_num_threads(2)
    else:
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.allow_tf32=True
    manifest=json.loads(args.manifest.read_text())
    data=manifest['datasets']
    names=manifest['class_names']
    args.out.mkdir(parents=True,exist_ok=True)
    done=args.out/'final.json'
    if done.exists():
        print(f'already finished: {done}',flush=True)
        return
    if args.variant=='boundary_followup':
        from boundary_followup import BoundaryFollowup
        model=BoundaryFollowup(names,args.weights)
    elif args.variant.startswith('vssd_'):
        from vssd_model import VSSDSegmenter
        model=VSSDSegmenter(names['cugmine'],args.variant,args.weights)
    elif args.variant in ('class_queries','overlap_zoom'):
        from alternative_models import ClassQuerySegmenter, OverlapZoomSegmenter
        model_type=ClassQuerySegmenter if args.variant=='class_queries' else OverlapZoomSegmenter
        model=model_type(names,args.weights)
    else:
        model=MultiDomainModel(names,args.variant,args.weights)
    model=model.to(device)
    params=sum(p.numel() for p in model.parameters())
    if params>=100_000_000:
        raise ValueError(f'Model exceeds parameter cap: {params}')
    encoder_ids={id(p) for p in model.encoder.parameters()}
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([
        {'params':[p for p in trainable if id(p) in encoder_ids],'lr':3e-5},
        {'params':[p for p in trainable if id(p) not in encoder_ids],'lr':3e-4},
    ],weight_decay=.04)
    shape_targets=args.variant.startswith('topology') or args.variant=='boundary_followup'
    dataset_type=Tiles
    if args.variant in ('vssd_region_geometry','vssd_region_geometry_color'):
        dataset_type=GeometryTiles
        shape_targets=True
    trainsets={d:dataset_type(s['train'],d,names[d],args.size,True,shape_targets) for d,s in data.items()}
    evalsets={bucket:{d:DataLoader(Tiles(s[bucket],d,names[d],args.eval_size),
                                     batch_size=1,num_workers=args.workers,pin_memory=device.type=='cuda')
                         for d,s in data.items()} for bucket in ('val','test')}
    last=args.out/'last.pt'
    best_path=args.out/'best.pt'
    epoch,best,stale,best_epoch=1,-1,0,0
    if last.exists():
        recovery=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(recovery['model'])
        optimizer.load_state_dict(recovery['optimizer'])
        epoch,best,stale,best_epoch=recovery['epoch']+1,recovery['best'],recovery['stale'],recovery['best_epoch']
    atomic(args.out/'run.json',{'variant':args.variant,'params':params,
                                'trainable_params':sum(p.numel() for p in trainable),
                                'initial_weights':str(args.weights),'parent_epoch':getattr(model,'parent_epoch',None),
                                'pretrained_parameter_coverage':getattr(model,'pretrain_coverage',None),
                                'patience':args.patience,'max_epochs':args.max_epochs,'accumulate':args.accumulate,
                                'seed':args.seed,'size':args.size,'eval_size':args.eval_size,
                                'per_domain_per_epoch':args.per_domain,'source_notes':manifest.get('notes',{})})
    if args.variant=='boundary_followup' and not (args.out/'parent_validation.json').exists():
        reference=evaluate(model,evalsets['val'],names,device,enabled=False)
        parent_miou=reference['equal_domain_mean_miou']
        if not math.isfinite(parent_miou):
            raise ValueError('Nonfinite parent validation score')
        atomic(args.out/'parent_validation.json',reference)
        print(f'parent validation mIoU={parent_miou:.6f}',flush=True)
    print(f'{args.variant} params={params:,}, datasets={list(data)}, start={epoch}',flush=True)
    while stale<args.patience and (args.max_epochs is None or epoch<=args.max_epochs):
        model.train()
        lr_factor=min(1,epoch/3)*(.10+.90*(1+math.cos(math.pi*min(1,max(0,(epoch-3)/70))))/2)
        for group,initial in zip(optimizer.param_groups,(3e-5,3e-4)):
            group['lr']=initial*lr_factor
        train_loaders={}
        for i,(domain,dataset) in enumerate(trainsets.items()):
            sample_count=min(args.per_domain,2*len(dataset))
            sample=per_epoch_indices(len(dataset),sample_count,epoch,args.seed+1000*i)
            train_loaders[domain]=DataLoader(torch.utils.data.Subset(dataset,sample),batch_size=args.batch_size,
                          num_workers=args.workers,pin_memory=device.type=='cuda')
        steps=max(map(len,train_loaders.values()))
        iterators={domain:iter(loader) for domain,loader in train_loaders.items()}
        optimizer.zero_grad(set_to_none=True)
        for step in range(steps):
            active=[domain for domain,loader in train_loaders.items()
                    if (step+1)*len(loader)//steps != step*len(loader)//steps]
            group_size=min(args.accumulate,steps-step//args.accumulate*args.accumulate)
            for domain in active:
                rgb,label,distance=next(iterators[domain])
                rgb=rgb.to(device,non_blocking=True).float()/255
                label=label.to(device,non_blocking=True).long()
                if isinstance(distance,dict):
                    distance={key:field.to(device,non_blocking=True) for key,field in distance.items()}
                else:
                    distance=distance.to(device,non_blocking=True)
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    loss=train_loss(model,domain,rgb,label,distance,names[domain])
                (loss/(len(active)*group_size)).backward()
            if (step+1)%args.accumulate==0 or step+1==steps:
                torch.nn.utils.clip_grad_norm_(trainable,2,error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step==0 or (step+1)%80==0:
                print(f'epoch={epoch} mixed_step={step+1} last_domain_loss={loss.detach().item():.4f}',flush=True)
        validation=evaluate(model,evalsets['val'],names,device)
        score=validation['equal_domain_mean_miou']
        if not math.isfinite(score):
            raise ValueError('Nonfinite validation score')
        if score>best:
            best,best_epoch,stale=score,epoch,0
            torch.save({'model':model.state_dict(),'epoch':epoch},best_path.with_suffix('.tmp'))
            os.replace(best_path.with_suffix('.tmp'),best_path)
        else:
            stale+=1
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
                    'best':best,'stale':stale,'best_epoch':best_epoch},last.with_suffix('.tmp'))
        os.replace(last.with_suffix('.tmp'),last)
        snapshot={'epoch':epoch,'best_epoch':best_epoch,'stale':stale,'validation':validation}
        atomic(args.out/'latest.json',snapshot)
        with (args.out/'epochs.jsonl').open('a') as log:
            log.write(json.dumps(snapshot)+'\n')
        print(json.dumps(snapshot),flush=True)
        epoch+=1
    selected=torch.load(best_path,map_location='cpu',weights_only=True)
    model.load_state_dict(selected['model'])
    final={'best_epoch':selected['epoch'],'last_epoch':epoch-1,'params':params,
           'stop_reason':'early_stopping' if stale>=args.patience else 'max_epochs',
           'validation':evaluate(model,evalsets['val'],names,device),
           'test':evaluate(model,evalsets['test'],names,device,final_dir=args.out/'previews')}
    if args.variant not in ('baseline','vssd_base'):
        final['test_without_module']=evaluate(model,evalsets['test'],names,device,False,args.out/'diagnostic_disabled')
    if args.variant in ('vssd_region_color','vssd_region_geometry_color'):
        final['test_without_color']=evaluate(model,evalsets['test'],names,device,
                                             final_dir=args.out/'diagnostic_color_disabled',color_enabled=False)
        on=final['test']['domains']['cugmine']
        off=final['test_without_color']['domains']['cugmine']
        rate_fields=('grass_to_bare','bare_to_grass','grass_to_forest','forest_to_grass')
        final['color_change_pp']={
            'miou':100*(on['miou']-off['miou']),
            'class_iou':{key:100*(value-off['iou'][key])
                         for key,value in on['iou'].items() if value is not None and off['iou'][key] is not None},
            'confusion_rates':{key:100*(on[key]['rate']-off[key]['rate']) for key in rate_fields
                               if on[key]['rate'] is not None and off[key]['rate'] is not None},
        }
    atomic(done,final)
    print(f'completed {args.variant}: {done}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--variant',choices=['baseline','color_consensus','topology_dino','topology_convnext','boundary_followup','class_queries','overlap_zoom',
                                 'vssd_base','vssd_region','vssd_region_geometry','vssd_region_color',
                                 'vssd_region_geometry_color'],required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--size',type=int,default=384)
    p.add_argument('--eval-size',type=int,default=512)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--per-domain',type=int,default=320)
    p.add_argument('--accumulate',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--max-epochs',type=int)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if any(s<32 or s%32 for s in (a.size,a.eval_size)):
        p.error('Image sizes must be multiples of 32')
    if min(a.accumulate,a.batch_size,a.per_domain,a.patience)<1:
        p.error('Batch, accumulation, samples and patience must be positive')
    train(a)
