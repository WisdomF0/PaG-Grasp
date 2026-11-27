"""Classify strict-pair predicted centers using real current/other target masks."""
import argparse
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

from pag_grasp.data import GraspDataset


def in_mask(mask,point):
    x,y=point[:2]
    h,w=mask.shape
    return bool(math.isfinite(x) and math.isfinite(y) and
                0<=x<w and 0<=y<h and mask[int(y),int(x)]>0)


def run(args):
    rows=[json.loads(x) for x in Path(args.diagnostics).read_text().splitlines()]
    keys={k for r in rows for k in (r['a'],r['b'])}
    ds=GraspDataset(args.root,args.manifest,'val')
    index={r['key']:i for i,r in enumerate(ds.rows)}
    masks={k:ds[index[k]]['mask'] for k in keys}
    result=[]
    for r in rows:
        item={'scene_id':r['scene_id'],'a':r['a'],'b':r['b'],'both_box_hit':r['both_box_hit'],
              'pair_success':r['pair_success']}
        for side,other in (('a','b'),('b','a')):
            point=r['pred_'+side]
            own=in_mask(masks[r[side]],point)
            wrong=in_mask(masks[r[other]],point)
            item[side+'_own_mask']=own;item[side+'_other_mask']=wrong
            item[side+'_center_class']='own' if own else ('other_target' if wrong else 'neither')
        result.append(item)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for row in result:f.write(json.dumps(row)+'\n')
    summary={}
    for name,subset in (('all',result),('both_boxes_hit',[r for r in result if r['both_box_hit']]),
                        ('some_box_miss',[r for r in result if not r['both_box_hit']])):
        occurrences=[r[s+'_center_class'] for r in subset for s in ('a','b')]
        summary[name]={'pairs':len(subset),'prompt_occurrences':len(occurrences),
                       'center_class_counts':dict(Counter(occurrences)),
                       'both_pred_centers_in_own_masks':sum(r['a_own_mask'] and r['b_own_mask'] for r in subset),
                       'both_success':sum(r['pair_success'] for r in subset)}
    Path(args.summary).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/pair_v3_validation_manifest.jsonl')
    p.add_argument('--diagnostics',default='docs/logs/pair_v4/pair_diagnostics.jsonl')
    p.add_argument('--output',default='docs/logs/pair_v4/prediction_mask_classes.jsonl')
    p.add_argument('--summary',default='docs/logs/pair_v4/prediction_mask_summary.json')
    run(p.parse_args())
