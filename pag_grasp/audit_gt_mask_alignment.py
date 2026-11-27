"""Measure whether valid grasp centers actually lie inside their target part mask."""
import argparse
import json
import math
from pathlib import Path

from pag_grasp.data import GraspDataset


def hit(mask,point):
    x,y=map(float,point)
    h,w=mask.shape
    return bool(math.isfinite(x) and math.isfinite(y) and 0<=x<w and 0<=y<h
                and mask[int(y),int(x)]>0)


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    keys={k for p in pairs for k in (p['a'],p['b'])}
    ds=GraspDataset(args.root,args.manifest,args.split)
    index={r['key']:i for i,r in enumerate(ds.rows)}
    items={}
    for key in keys:
        s=ds[index[key]]
        flags=[hit(s['mask'],row[1:3]) for row in s['grasp']]
        items[key]={'scene_id':s['scene_id'],'prompt':s['prompt'],
                    'valid_gt_count':len(flags),'first_gt_center_in_mask':bool(flags[0]) if flags else False,
                    'any_gt_center_in_mask':any(flags),'gt_centers_in_mask':sum(flags),
                    'gt_center_total':len(flags)}
    pair_first=sum(items[p['a']]['first_gt_center_in_mask'] and
                   items[p['b']]['first_gt_center_in_mask'] for p in pairs)
    pair_any=sum(items[p['a']]['any_gt_center_in_mask'] and
                 items[p['b']]['any_gt_center_in_mask'] for p in pairs)
    result={'split':args.split,'pairs':len(pairs),'pair_scenes':len({p['scene_id'] for p in pairs}),
            'unique_prompts':len(keys),'first_center_in_mask_prompts':sum(x['first_gt_center_in_mask'] for x in items.values()),
            'any_center_in_mask_prompts':sum(x['any_gt_center_in_mask'] for x in items.values()),
            'both_first_centers_in_masks_pairs':pair_first,
            'both_any_centers_in_masks_pairs':pair_any,
            'all_gt_centers_in_mask_fraction':sum(x['gt_centers_in_mask'] for x in items.values())/
                max(1,sum(x['gt_center_total'] for x in items.values()))}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    with Path(args.details).open('w') as f:
        for key,row in items.items():f.write(json.dumps({'key':key,**row},ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',required=True)
    p.add_argument('--pairs',required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--details',required=True)
    run(p.parse_args())
