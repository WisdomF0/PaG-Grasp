"""Validation-only calibration of the existing Dense score A_T**gamma * Q_g."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch

from pag_grasp.data import GraspLabelDataset
from pag_grasp.evaluate import rotated_iou
from pag_grasp.model import PaGGraspHeads, decode_top1


def score_with_gamma(pred, gamma):
    """Keep geometry and decoder fixed; gamma=1 is bitwise original fusion."""
    a, q = pred['part_prob'], pred['grasp_quality']
    if a.min() < 0 or a.max() > 1 or q.min() < 0 or q.max() > 1:
        raise ValueError('Expected sigmoid probabilities in [0,1]')
    score = a * q if gamma == 1 else a.pow(gamma) * q
    return {**pred, 'target_score': score}


def assess(grasp, gt):
    ious = []
    angles = []
    for row in gt:
        target = [float(row[1]), float(row[2]), float(row[3]), float(row[4]), math.radians(float(row[5]))]
        ious.append(rotated_iou(grasp, target))
        angles.append(abs((grasp[4] - target[4] + math.pi/2) % math.pi - math.pi/2))
    return max(ious, default=0.), any(i > .25 and a < math.pi/6 for i, a in zip(ious, angles)), \
        any(i > .5 and a < math.pi/6 for i, a in zip(ious, angles))


def paired_summary(records, pairs):
    rows = [p for p in pairs if p['a'] in records and p['b'] in records]
    if not rows:
        raise ValueError('No pairs in evaluation split')
    a = [records[p['a']] for p in rows]
    b = [records[p['b']] for p in rows]
    pa = sum(r['success_25'] for r in a)/len(rows)
    pb = sum(r['success_25'] for r in b)/len(rows)
    both = sum(x['success_25'] and y['success_25'] for x, y in zip(a, b))/len(rows)
    near = sum(math.dist(x['prediction'][:2], y['prediction'][:2]) < 10
               for x, y in zip(a, b))/len(rows)
    return {'pairs': len(rows), 'pair_scenes': len({p['scene_id'] for p in rows}),
            'pair_p_a': pa, 'pair_p_b': pb, 'pair_success_25': both,
            'pair_independent_reference': pa*pb, 'pair_delta_independence': both-pa*pb,
            'pair_pred_centers_within_10px': near}


def run(args):
    if args.split != 'val' and not args.allow_test:
        raise ValueError('Calibration is validation-only; test requires --allow-test after fixing gamma')
    gammas = [float(x) for x in args.gammas.split(',')]
    if len(set(gammas)) != len(gammas) or any(x <= 0 for x in gammas):
        raise ValueError('Gammas must be unique and positive')
    ds = GraspLabelDataset(args.root, args.manifest, args.split)
    pairs = [json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    device = torch.device(args.device)
    model = PaGGraspHeads(ck['z_dim']).to(device).eval()
    model.load_state_dict(ck['model'])
    cache = Path(args.features)
    records = {g: {} for g in gammas}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for sample in ds:
            key, scene = sample['key'], sample['scene_id']
            f = torch.load(cache/(key+'.pt'), map_location='cpu', weights_only=True)
            patch = torch.load(cache/(scene+'.dino.pt'), map_location='cpu', weights_only=True)
            pred = model(patch.float()[None].to(device), f['z'].float()[None].to(device),
                         f['box'].float()[None].to(device))
            for gamma in gammas:
                adjusted = score_with_gamma(pred, gamma)
                if gamma == 1 and not torch.equal(adjusted['target_score'], pred['target_score']):
                    raise AssertionError('Gamma=1 did not preserve original score')
                g = decode_top1(adjusted, min_wh=(20,5))[0].cpu()
                scale, left, top = f['transform']
                g[0] = (g[0]-left)/scale; g[1] = (g[1]-top)/scale; g[2:4] /= scale
                grasp = g.tolist()
                iou, ok25, ok50 = assess(grasp, sample['grasp'])
                records[gamma][key] = {'key': key, 'scene_id': scene, 'prompt': sample['prompt'],
                                       'prediction': grasp, 'max_iou': iou,
                                       'success_25': ok25, 'success_50': ok50}
    rows = []
    for gamma in gammas:
        data = records[gamma]
        summary = {'gamma': gamma, 'prompts': len(data), 'scenes': len({v['scene_id'] for v in data.values()}),
                   'success_25': sum(v['success_25'] for v in data.values())/len(data),
                   'success_50': sum(v['success_50'] for v in data.values())/len(data),
                   'mean_iou': sum(v['max_iou'] for v in data.values())/len(data),
                   **paired_summary(data, pairs)}
        rows.append(summary)
        path = out/f'gamma_{gamma:g}.jsonl'
        with path.open('w') as handle:
            for row in data.values(): handle.write(json.dumps(row, ensure_ascii=False)+'\n')
    with (out/'gamma_sweep.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/fyh/data')
    p.add_argument('--manifest', default='runs/manifest_1000.jsonl')
    p.add_argument('--features', default='runs/features_1000')
    p.add_argument('--pairs', default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--checkpoint', default='reports/backups/o0_best_original.pt')
    p.add_argument('--split', default='val')
    p.add_argument('--gammas', default='0.5,0.75,1,1.25,1.5,2')
    p.add_argument('--output', default='runs/gamma_o0_val')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--allow-test', action='store_true')
    run(p.parse_args())
