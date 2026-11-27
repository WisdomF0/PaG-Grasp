"""Recompute every saved model prediction under one label and grasp metric rule."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from PIL import Image

from pag_grasp.evaluate import rotated_iou


def evaluate_grasp(prediction, gt):
    g=prediction[:5]
    scored=[]
    for row in gt:
        target=[float(row[1]),float(row[2]),float(row[3]),float(row[4]),math.radians(float(row[5]))]
        iou=rotated_iou(g,target)
        angle=abs((g[4]-target[4]+math.pi/2)%math.pi-math.pi/2)
        scored.append((iou,angle))
    return (max((s[0] for s in scored),default=0.),
            any(i>.25 and a<math.pi/6 for i,a in scored),
            any(i>.5 and a<math.pi/6 for i,a in scored))


def run(args):
    manifest={r['key']:r for r in map(json.loads,Path(args.manifest).read_text().splitlines())
              if r['split']==args.split}
    predictions={name:{r['key']:r for r in map(json.loads,Path(path).read_text().splitlines())}
                 for name,path in args.prediction}
    expected=set(manifest)
    for name,records in predictions.items():
        if set(records)!=expected:
            raise ValueError(f'{name}: {len(expected-set(records))} missing and {len(set(records)-expected)} extra keys')
        for key,record in records.items():
            if record['scene_id']!=manifest[key]['scene_id'] or record['prompt']!=manifest[key]['prompt']:
                raise ValueError(f'{name}: prompt or scene mismatch at {key}')
    root=Path(args.root)
    dimensions={}
    rows=[]
    for key,row in manifest.items():
        scene=row['scene_id']
        if scene not in dimensions:
            with Image.open(root/'grasp-anything/image'/(scene+'.jpg')) as image:
                dimensions[scene]=image.size
        width,height=dimensions[scene]
        gt=torch.load(root/'grasp-anything-pp/grasp_label_positive'/(key+'.pt'),weights_only=True).float().reshape(-1,6)
        valid=torch.isfinite(gt).all(1)&(gt[:,3]>=20)&(gt[:,4]>=5)&(gt[:,1]>=0)&(gt[:,1]<width)&(gt[:,2]>=0)&(gt[:,2]<height)
        gt=gt[valid]
        for name,records in predictions.items():
            p=records[key]
            iou,ok25,ok50=evaluate_grasp(p['prediction'],gt)
            if 'success_25' in p and p['success_25']!=ok25:
                raise ValueError(f'{name}: inconsistent success_25 at {key}')
            if 'max_iou' in p and abs(p['max_iou']-iou)>1e-5:
                raise ValueError(f'{name}: inconsistent IoU at {key}')
            rows.append({'model':name,'key':key,'scene_id':scene,'prompt':row['prompt'],
                         'gt_count':len(gt),'max_iou':iou,'success_25':int(ok25),'success_50':int(ok50),
                         'x':p['prediction'][0],'y':p['prediction'][1],
                         'w':p['prediction'][2],'h':p['prediction'][3],
                         'theta_rad':p['prediction'][4]})
    destination=Path(args.output);destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    for name in predictions:
        part=[r for r in rows if r['model']==name]
        summary[name]={'prompts':len(part),'scenes':len({r['scene_id'] for r in part}),
                       'success_25':sum(r['success_25'] for r in part)/len(part),
                       'success_50':sum(r['success_50'] for r in part)/len(part),
                       'mean_iou':sum(r['max_iou'] for r in part)/len(part)}
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='/home/fyh/data')
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--split',default='test')
    parser.add_argument('--prediction',nargs=2,action='append',metavar=('NAME','JSONL'),required=True)
    parser.add_argument('--output',default='reports/metrics_recomputed.csv')
    run(parser.parse_args())
