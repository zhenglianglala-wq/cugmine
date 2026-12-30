"""Evaluate inference-time boundary interventions on the frozen geographic test set."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from boundary_followup import BoundaryFollowup
from train import Tiles, report, road_water_counts


def max_square(x, radius):
    kernel = 2 * radius + 1
    x = F.max_pool2d(x, (1, kernel), stride=1, padding=(0, radius))
    return F.max_pool2d(x, (kernel, 1), stride=1, padding=(radius, 0))


def prefix_variants(parent, rgb):
    fine, region, _ = parent.extract_fields(rgb)
    contour = parent.contour(fine).sigmoid()
    context = F.interpolate(parent.context(region), size=fine.shape[-2:], mode='bilinear', align_corners=False)
    states = {'': (parent.classify(fine).float(), [])}
    for radius, editor in zip(parent.radii, parent.edit):
        for mask, (scores, bands) in tuple(states.items()):
            onehot = F.one_hot(scores.argmax(1), scores.shape[1]).permute(0, 3, 1, 2).float()
            band = (max_square(onehot, radius) + max_square(-onehot, radius)).amax(1, keepdim=True)
            change = editor(torch.cat((fine, context, scores.softmax(1), contour, band), dim=1)).float()
            states[f'{mask}+{2 * radius}'] = scores + change.tanh() * (2 * band), bands + [band]
    return fine, contour, states


def all_scores(model, rgb):
    def resize(logits, reference):
        return F.interpolate(logits, size=reference.shape[-2:], mode='bilinear', align_corners=False)

    fine, contour, states = prefix_variants(model.parent, rgb)
    refined, bands = states['+16+8+4']
    base = resize(refined, rgb)
    projected = model.projection(torch.cat((fine, refined.softmax(1), contour, *bands), dim=1))
    stripe = model.combine(torch.cat((projected, model.horizontal(projected),
                                     model.vertical(projected), model.dilated(projected)), dim=1))
    high = model.full(torch.cat((model.up(stripe), model.native(rgb)), dim=1))
    corrections = model.correction(high)
    scores = {f'band{mask or "_off"}': resize(value, rgb) for mask, (value, _) in states.items()}
    for name, indices in (('road_only', (0,)), ('water_only', (1,)), ('road_water', (0, 1))):
        score = base.clone()
        for i in indices:
            score[:, (model.road, model.water)[i]] += corrections[:, i]
        scores[name] = score
    return scores


def bootstrap(groups, keys):
    generator = np.random.default_rng(42)
    arrays = {key: np.stack([value[key] for value in groups.values()]) for key in keys}

    def miou(batch):
        diagonal = np.diagonal(batch, axis1=-2, axis2=-1)
        union = batch.sum(-2) + batch.sum(-1) - diagonal
        return (diagonal / np.maximum(1, union)).mean(-1)

    picks = generator.integers(len(groups), size=(4000, len(groups)))
    out = {}
    for a, b in [('band+16+8+4', 'band_off'), ('band+16+8+4', 'band+8+4'),
                 ('band+16+8+4', 'band+16+4'), ('band+16+8+4', 'band+16+8'),
                 ('road_only', 'band+16+8+4'), ('water_only', 'band+16+8+4'),
                 ('road_water', 'band+16+8+4')]:
        values = miou(arrays[a][picks].sum(1)) - miou(arrays[b][picks].sum(1))
        out[f'{a}_vs_{b}'] = (100 * np.quantile(values, [0.025, 0.975])).tolist()
    return out


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    config = json.loads(args.manifest.read_text())
    geography = json.loads(args.geography.read_text())['splits'][args.split]
    names = config['class_names']['cugmine']
    paths = config['datasets']['cugmine'][args.split]
    assert all(Path(image).stem == str(item['id']) and Path(image).parent.name == item['source_split']
               for (image, _), item in zip(paths, geography, strict=True))
    headset = BoundaryFollowup(config['class_names'], args.parent)
    headset.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu')['model'], strict=True)
    headset.eval()
    data = DataLoader(Tiles(paths, 'cugmine', names, 512), batch_size=1, num_workers=0)
    confusion = defaultdict(lambda: np.zeros((6, 6), dtype=np.int64))
    geometry = defaultdict(lambda: dict.fromkeys(
        ('narrow_road_total', 'narrow_road_hit', 'road_component_pixels', 'road_largest_fragment_pixels',
         'shore_false_water', 'shore_nonwater_pixels'), 0))
    groups = defaultdict(lambda: defaultdict(lambda: np.zeros((6, 6), dtype=np.int64)))
    for index, ((rgb, truth, _), info) in enumerate(zip(data, geography, strict=True)):
        rgb = rgb.float() / 255
        reference = truth[0].numpy()
        valid = reference < 6
        for key, logits in all_scores(headset, rgb).items():
            prediction = logits.argmax(1)[0].numpy()
            matrix = np.bincount(reference[valid] * 6 + prediction[valid], minlength=36).reshape(6, 6)
            confusion[key] += matrix
            groups[info['geographic_group']][key] += matrix
            if key in ('band_off', 'band+16+8+4', 'road_only', 'water_only', 'road_water'):
                road_water_counts(reference, prediction, names, geometry[key])
        if index == 0:
            scores = all_scores(headset, rgb)
            old, _ = headset(rgb, 'cugmine', enabled=False)
            new, _ = headset(rgb, 'cugmine')
            torch.testing.assert_close(scores['band+16+8+4'], old, rtol=0, atol=1e-6)
            torch.testing.assert_close(scores['road_water'], new, rtol=0, atol=1e-6)
        if (index + 1) % 25 == 0:
            print(f'{index + 1}/{len(paths)} tiles', flush=True)
    data = {name: report(torch.from_numpy(matrix), names) for name, matrix in confusion.items()}
    for key, counts in geometry.items():
        for name, num, den in (
            ('narrow_road_recall', 'narrow_road_hit', 'narrow_road_total'),
            ('road_largest_fragment', 'road_largest_fragment_pixels', 'road_component_pixels'),
            ('shore_false_water_rate', 'shore_false_water', 'shore_nonwater_pixels'),
        ):
            counts[name] = counts[num] / counts[den] if counts[den] else None
        data[key]['geometry'] = counts
    args.out.write_text(json.dumps({
        'split': args.split, 'tiles': len(paths), 'regions': len(groups),
        'inference_precision': 'CPU float32',
        'variants': data, 'paired_bootstrap_delta_miou_pp_95_ci': bootstrap(groups, data)
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('manifest', 'geography', 'parent', 'checkpoint', 'out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--threads', type=int, default=5)
    main(parser.parse_args())
