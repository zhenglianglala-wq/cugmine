"""Train on the geographic split, select by six-class validation mIoU."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import CLASSES, CUGRegionContourSegmenter, class_proportion_loss, contour_loss
from .idea_models import BoundaryBandSegmenter, ColorIsolationSegmenter, forward_variant


NUM_CLASSES = len(CLASSES)
IGNORE = 255


class MineTiles(Dataset):
    def __init__(self, root, entries, size, augment=False):
        self.size = size
        self.augment = augment
        self.paths = [
            tuple(root / folder / item['source_split'] / f"{item['id']}.tif"
                  for folder in ('img_dir', 'ann_dir'))
            for item in entries
        ]
        missing = [p for pair in self.paths for p in pair if not p.is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} missing tiles, first: {missing[0]}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image_path, mask_path = self.paths[index]
        with Image.open(image_path) as file, Image.open(mask_path) as mask_file:
            image = file.convert('RGB')
            mask = mask_file.copy()
        if image.size != mask.size:
            raise ValueError(f'RGB and label sizes differ for {image_path}')
        if image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.augment:
            for change in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
                           Image.Transpose.TRANSPOSE):
                if random.random() < 0.5:
                    image, mask = image.transpose(change), mask.transpose(change)
            for edit, bounds in [(ImageEnhance.Brightness, (.76, 1.25)),
                                 (ImageEnhance.Contrast, (.78, 1.25)),
                                 (ImageEnhance.Color, (.7, 1.3))]:
                if random.random() < 0.65:
                    image = edit(image).enhance(random.uniform(*bounds))
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        labels = torch.from_numpy(np.array(mask))
        if labels.ndim != 2 or torch.any((labels >= NUM_CLASSES) & (labels != IGNORE)):
            raise ValueError(f'Invalid segmentation labels in {mask_path}')
        return rgb, labels


def confusion_report(matrix):
    matrix = matrix.double().cpu()
    positives = matrix.diag()
    truth = matrix.sum(1)
    predicted = matrix.sum(0)
    iou = positives / (truth + predicted - positives).clamp_min(1)
    return {'mIoU': iou.mean().item(), 'OA': (positives.sum() / matrix.sum().clamp_min(1)).item(),
            'class_IoU': dict(zip(CLASSES, iou.tolist())), 'confusion': matrix.long().tolist()}


MODEL_TYPES = {
    'region': CUGRegionContourSegmenter,
    'color_isolation': ColorIsolationSegmenter,
    'boundary_bands': BoundaryBandSegmenter,
}


def model_step(model, rgb, experiment, *, enabled=True, labels=None):
    if experiment == 'region':
        scores, regions, edge = model(rgb, redistribute=enabled)
        return scores, regions, edge, None, None, {}
    return forward_variant(model, rgb, labels=labels, enabled=enabled)


def measure_structure(totals, truth, prediction):
    from scipy import ndimage
    connected = np.ones((3, 3), dtype=bool)
    for name, klass, max_size in [('small_water', 5, 1024), ('roads', 3, None)]:
        labeled, n = ndimage.label(truth == klass, structure=connected)
        chunks = ndimage.find_objects(labeled)
        for index, box in enumerate(chunks, 1):
            component = labeled[box] == index
            size = int(component.sum())
            if max_size is not None and size > max_size:
                continue
            match = component & (prediction[box] == klass)
            if name == 'small_water':
                totals[0] += 1
                totals[1] += int(match.sum() >= .5 * size)
            else:
                fragments, _ = ndimage.label(match, structure=connected)
                largest = np.bincount(fragments.ravel())[1:].max(initial=0)
                totals[2] += size
                totals[3] += largest
    kernel = ndimage.generate_binary_structure(2, 1)
    valid = truth < NUM_CLASSES
    for klass in range(NUM_CLASSES):
        a = (truth == klass) & valid
        b = (prediction == klass) & valid
        edge_a = a & ~ndimage.binary_erosion(a, structure=kernel, border_value=1)
        edge_b = b & ~ndimage.binary_erosion(b, structure=kernel, border_value=1)
        match_a = edge_a & ndimage.binary_dilation(edge_b, structure=kernel, iterations=2)
        match_b = edge_b & ndimage.binary_dilation(edge_a, structure=kernel, iterations=2)
        totals[4 + klass] += np.array([edge_a.sum(), edge_b.sum(), match_a.sum(), match_b.sum()])


def structure_report(totals):
    exact = {}
    for name, (target,pred,matched_target,matched_pred) in zip(CLASSES, totals[4:]):
        recall = matched_target / max(1,target)
        precision = matched_pred / max(1,pred)
        exact[name] = 2 * recall * precision / max(1e-8, recall + precision)
    return {'small_water_instances_le_1024px':totals[0],
            'small_water_at_least_half_recovered':totals[1],
            'small_water_instance_recall':totals[1] / max(1,totals[0]),
            'road_largest_matched_fragment_pixel_fraction':float(totals[3] / max(1,totals[2])),
            'boundary_F1_by_class_tolerance_2px':exact}


def evaluate(model, loader, device, redistribute, experiment='region', structure=False):
    model.eval()
    matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), device=device, dtype=torch.long)
    totals = [0, 0, 0, 0] + [np.zeros(4) for _ in CLASSES]
    with torch.inference_mode():
        for rgb, labels in loader:
            rgb = rgb.to(device, non_blocking=True).float().div_(255)
            labels = labels.to(device, non_blocking=True).long()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                scores, *_ = model_step(model, rgb, experiment, enabled=redistribute)
            predicts = scores.argmax(1)
            valid = labels != IGNORE
            encoded = labels[valid] * NUM_CLASSES + predicts[valid]
            matrix += torch.bincount(encoded, minlength=NUM_CLASSES**2).reshape_as(matrix)
            if structure:
                for truth, prediction in zip(labels.cpu().numpy(), predicts.cpu().numpy()):
                    measure_structure(totals, truth, prediction)
    result = confusion_report(matrix)
    if structure:
        result['structure'] = structure_report(totals)
    return result


def segmentation_loss(scores, labels, weights):
    valid = labels != IGNORE
    categorical = F.one_hot(labels.masked_fill(~valid, 0), NUM_CLASSES).permute(0, 3, 1, 2)
    categorical = categorical * valid.unsqueeze(1)
    probabilities = scores.float().softmax(dim=1) * valid.unsqueeze(1)
    intersection = (probabilities * categorical).sum((0, 2, 3))
    total = (probabilities + categorical).sum((0, 2, 3))
    present = categorical.sum((0, 2, 3)) > 0
    dice = (2 * intersection + 1) / (total + 1)
    ce = F.cross_entropy(scores.float(), labels, weight=weights, ignore_index=IGNORE, reduction='none')
    ce = ce.sum() / weights[labels[valid]].sum().clamp_min(1)
    return ce + 0.5 * ((1 - dice) * present).sum() / present.sum().clamp_min(1)


def update_early_stop(current, best, previous_stale):
    if not math.isfinite(current):
        raise ValueError(f'Nonfinite validation mIoU: {current}')
    return (current, 0, True) if current > best else (best, previous_stale + 1, False)


def atomic_save(obj, target):
    temp = target.with_suffix('.tmp')
    torch.save(obj, temp)
    os.replace(temp, target)


def write_report(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temp, path)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(2)

    manifest = json.loads(args.manifest.read_text())
    splits = manifest['splits']
    generators = torch.Generator().manual_seed(args.seed)
    datasets = {key: MineTiles(args.data, entries, args.size, augment=key == 'train')
                for key, entries in splits.items()}
    if args.jiangxi is not None:
        external = [{'id':path.stem, 'source_split':''}
                    for path in sorted((args.jiangxi / 'img_dir').glob('*.tif'))]
        if len(external) != 101 or len({item['id'].split('_')[0] for item in external}) != 34:
            raise ValueError('Expected the Jiangxi held-out split of 101 images in 34 map sheets.')
        datasets['jiangxi'] = MineTiles(args.jiangxi, external, args.size)
    loaders = {key: DataLoader(dataset, batch_size=args.batch_size, shuffle=key == 'train',
                               num_workers=args.workers, pin_memory=device.type == 'cuda',
                               persistent_workers=args.workers > 0,
                               generator=generators if key == 'train' else None)
               for key, dataset in datasets.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    last_path = args.out / 'last.pt'
    best_path = args.out / 'best.pt'
    if best_path.is_file() and not last_path.is_file() and not (args.out/'final.json').exists():
        raise FileNotFoundError(f'Checkpoint directory is incomplete: {last_path}')
    if (args.out / 'final.json').is_file():
        print(f'Run already finished: {args.out}', flush=True)
        return
    last = torch.load(last_path, map_location='cpu', weights_only=True) if last_path.is_file() else None
    model = MODEL_TYPES[args.experiment](weights=None if last else args.weights, backbone_name=args.backbone)
    params = sum(p.numel() for p in model.parameters())
    if params >= 100_000_000:
        raise ValueError(f'Parameter cap exceeded: {params:,}')
    model = model.to(device)
    backbone = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': args.backbone_lr},
                                   {'params': head, 'lr': args.head_lr}], weight_decay=0.04)
    if last:
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        epoch = last['epoch'] + 1
        best, stale, best_epoch = last['best'], last['stale'], last['best_epoch']
        generators.set_state(last['loader_rng'])
    else:
        epoch, best, stale, best_epoch = 1, -1.0, 0, 0
    frequency = torch.tensor(manifest['summary']['train']['class_pixels'], dtype=torch.float32)
    weights = ((frequency / frequency.mean()).clamp_min(.015) ** -.25).clamp(.7, 1.7).to(device)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    write_report(args.out / 'run.json', {'arguments': config, 'parameters':params,
                                        'split_sizes':{k:len(v) for k,v in datasets.items()},
                                        'metric':'six-class global macro IoU', 'patience':args.patience})
    print(f'params={params:,} device={device} starting_epoch={epoch} patience={args.patience}', flush=True)
    while stale < args.patience and (args.max_epochs is None or epoch <= args.max_epochs):
        start = time.monotonic()
        model.train()
        progress = min(1.0, max(0.0, (epoch - 3) / 97))
        factor = min(1.0, epoch / 3) * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        for group, lr in zip(optimizer.param_groups, (args.backbone_lr, args.head_lr)):
            group['lr'] = lr * factor
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loaders['train'])
        epoch_loss = 0.0
        for batch, (rgb, labels) in enumerate(loaders['train']):
            rgb = rgb.to(device, non_blocking=True).float().div_(255)
            labels = labels.to(device, non_blocking=True).long()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                score, regions, edge, base, extra, _ = model_step(
                    model, rgb, args.experiment, labels=labels)
                loss = (segmentation_loss(score, labels, weights)
                        + 0.2 * class_proportion_loss(regions, labels)
                        + 0.1 * contour_loss(edge.float(), labels))
                if base is not None:
                    loss = loss + 0.3 * segmentation_loss(base, labels, weights) + 0.2 * extra
            group_size = min(args.accumulate, n_batches - batch // args.accumulate * args.accumulate)
            (loss / group_size).backward()
            if (batch + 1) % args.accumulate == 0 or batch + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.detach())
            if batch == 0 or (batch + 1) % 100 == 0:
                print(f'epoch={epoch} step={batch + 1}/{n_batches} loss={float(loss.detach()):.4f}', flush=True)
        validation = evaluate(model, loaders['val'], device, redistribute=True, experiment=args.experiment)
        best, stale, improved = update_early_stop(validation['mIoU'], best, stale)
        if improved:
            best_epoch = epoch
            atomic_save({'model': model.state_dict(), 'epoch': epoch, 'validation': validation}, best_path)
        atomic_save({'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'epoch':epoch,
                     'best':best, 'best_epoch':best_epoch, 'stale':stale, 'loader_rng':generators.get_state()}, last_path)
        report = {'epoch':epoch,'training_loss':epoch_loss / n_batches,'validation':validation,
                  'best_epoch':best_epoch,'best_mIoU':best,'stale_epochs':stale,
                  'seconds':round(time.monotonic() - start, 2)}
        print(json.dumps(report), flush=True)
        with (args.out / 'epochs.jsonl').open('a') as out:
            out.write(json.dumps(report) + '\n')
        epoch += 1

    selected = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model'])
    results = {'best_epoch':best_epoch, 'mIoU_target':0.95, 'parameters':params,
               'experiment':args.experiment,
               'stop_reason':'early_stopping' if stale >= args.patience else 'max_epochs',
               'completed_epochs':epoch - 1, 'stale_epochs':stale, 'validation':selected['validation']}
    for name in ('val', 'test', 'jiangxi'):
        if name in loaders:
            results[f'{name}_comparison'] = {
                'enabled':evaluate(model, loaders[name], device, True, args.experiment, structure=True),
                'disabled':evaluate(model, loaders[name], device, False, args.experiment, structure=True)}
    if args.experiment != 'region':
        model.eval()
        # Use geographically held-out images only for illustrations after model selection.
        with torch.inference_mode():
            for index in range(min(6, len(datasets['val']))):
                image, _ = datasets['val'][index]
                rgb = image[None].to(device).float() / 255
                prediction, _, _, _, _, diagnostics = model_step(model, rgb, args.experiment)
                name = datasets['val'].paths[index][0].stem
                model.save_example(rgb, prediction.argmax(1), diagnostics, args.out / 'previews' / name)
    write_report(args.out / 'final.json', results)
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--jiangxi', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--weights', type=str)
    parser.add_argument('--backbone', choices=('dinov3', 'dinov2'), default='dinov3')
    parser.add_argument('--experiment', choices=tuple(MODEL_TYPES), default='region')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--backbone-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=3e-4)
    parsed = parser.parse_args()
    if any(value < 1 for value in (parsed.patience, parsed.batch_size, parsed.accumulate)):
        parser.error('patience, batch-size and accumulate must be positive')
    train(parsed)
