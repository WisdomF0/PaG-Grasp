"""Mine conservative prompt-swap pairs from the same scene."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from pag_grasp.data import GraspDataset
from pag_grasp.evaluate import rotated_iou
import math


def build_pairs(root, manifest, output, min_distance=28., max_mask_iou=.1, split='train', max_gt_iou=.1):
    ds=GraspDataset(root,manifest,split)
    groups=defaultdict(list)
    for i,row in enumerate(ds.rows):groups[row['scene_id']].append(i)
    pairs=[]
    for scene,indices in groups.items():
        if len(indices)<2:continue
        samples=[ds[i] for i in indices]
        for a in range(len(samples)):
            for b in range(a+1,len(samples)):
                sa,sb=samples[a],samples[b]
                # Only compare unambiguously different object IDs and distinct text.
                if sa['key'].split('_')[1] == sb['key'].split('_')[1]:continue
                if sa['prompt'].strip().lower() == sb['prompt'].strip().lower():continue
                if not len(sa['grasp']) or not len(sb['grasp']):continue
                ma=sa['mask'].astype(bool);mb=sb['mask'].astype(bool)
                union=np.logical_or(ma,mb).sum()
                iou=np.logical_and(ma,mb).sum()/union if union else 1.
                if iou>=max_mask_iou:continue
                ca=sa['grasp'][:,1:3].numpy();cb=sb['grasp'][:,1:3].numpy()
                dist=np.linalg.norm(ca[:,None,:]-cb[None,:,:],axis=-1)
                if dist.min()<min_distance:continue
                ga=sa['grasp'][:,1:].tolist();gb=sb['grasp'][:,1:].tolist()
                overlap=max((rotated_iou([*u[:4],math.radians(u[4])],
                                         [*v[:4],math.radians(v[4])]) for u in ga for v in gb),default=1.)
                if overlap>=max_gt_iou:continue
                pairs.append({'scene_id':scene,'a':sa['key'],'b':sb['key'],
                              'point_a':ca[0].tolist(),'point_b':cb[0].tolist(),
                              'mask_iou':float(iou),'min_center_distance':float(dist.min()),'max_gt_iou':float(overlap)})
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w') as f:
        for p in pairs:f.write(json.dumps(p)+'\n')
    print('eligible_pairs',len(pairs),'scenes',len({p['scene_id'] for p in pairs}))
    return pairs

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest.jsonl');p.add_argument('--output',default='runs/pairs.jsonl')
    p.add_argument('--split',default='train');p.add_argument('--max-gt-iou',type=float,default=.1);p.add_argument('--min-distance',type=float,default=28.);p.add_argument('--max-mask-iou',type=float,default=.1)
    a=p.parse_args();build_pairs(a.root,a.manifest,a.output,a.min_distance,a.max_mask_iou,a.split,a.max_gt_iou)
