"""Audit existing strict train pairs and write a scene-weighted sampler inventory."""
import argparse
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    train_manifest=Path(args.manifest)
    train_rows={r['key']:r for r in map(json.loads,train_manifest.read_text().splitlines()) if r['split']=='train'}
    train_scenes={r['scene_id'] for r in train_rows.values()}
    forbidden=set()
    for path in args.exclude_manifest:
        forbidden|={r['scene_id'] for r in map(json.loads,Path(path).read_text().splitlines())}
    bad=[];groups=defaultdict(list)
    for p in pairs:
        if (p['a'] not in train_rows or p['b'] not in train_rows or
            p['scene_id'] not in train_scenes or p['scene_id'] in forbidden or
            train_rows[p['a']]['scene_id']!=p['scene_id'] or
            train_rows[p['b']]['scene_id']!=p['scene_id'] or
            p['a'].split('_')[1]==p['b'].split('_')[1] or
            p['mask_iou']>=.1 or p['max_gt_iou']>=.1 or p['min_center_distance']<28):
            bad.append(p)
        groups[p['scene_id']].append(p)
    if bad:raise ValueError(f'{len(bad)} invalid or leaked pairs')
    counts=np.array([len(v) for v in groups.values()])
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    examples=[]
    for scene,items in list(sorted(groups.items()))[:12]:
        p=items[0]
        examples.append({**p,'prompt_a':train_rows[p['a']]['prompt'],
                         'prompt_b':train_rows[p['b']]['prompt']})
    result={'train_manifest':str(train_manifest),
            'train_manifest_sha256':hashlib.sha256(train_manifest.read_bytes()).hexdigest(),
            'train_scenes':len(train_scenes),'train_prompts':len(train_rows),
            'pair_scenes':len(groups),'pairs':len(pairs),
            'unique_pair_prompts':len({k for p in pairs for k in (p['a'],p['b'])}),
            'pairs_per_scene_quantiles':list(map(float,np.quantile(counts,[0,.25,.5,.75,.9,1]))),
            'max_mask_iou':max(p['mask_iou'] for p in pairs),
            'max_cross_gt_iou':max(p['max_gt_iou'] for p in pairs),
            'min_cross_gt_center_distance_px':min(p['min_center_distance'] for p in pairs),
            'overlap_with_excluded_scenes':len(set(groups)&forbidden),
            'invalid_pairs':len(bad),'scene_weighted_sampling':True,
            'examples':examples}
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='examples'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',default='runs/pairs_train_strict_1000.jsonl')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--exclude-manifest',action='append',default=['runs/pair_v3_validation_manifest.jsonl',
        'runs/final_test_manifest.jsonl','runs/dpag_final_manifest.jsonl',
        'runs/dense_depth_final_manifest.jsonl'])
    p.add_argument('--output',default='docs/logs/pair_v4/train_pair_inventory.json')
    run(p.parse_args())
