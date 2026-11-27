"""Validation-only check whether noisy dense-score peaks cause paired failures."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from pag_grasp.data import GraspLabelDataset
from pag_grasp.model import PaGGraspHeads,decode_top1
from pag_grasp.sweep_gamma import assess,paired_summary


def smooth_score(score,sigma):
    if sigma==0:return score
    radius=max(1,math.ceil(3*sigma))
    x=torch.arange(-radius,radius+1,device=score.device,dtype=score.dtype)
    kernel=torch.exp(-.5*(x/sigma).square());kernel/=kernel.sum()
    k=(kernel[:,None]*kernel[None,:])[None,None]
    return F.conv2d(F.pad(score,(radius,)*4,mode='replicate'),k)


def run(args):
    if args.split!='val':raise ValueError('Smoothing calibration is validation-only')
    sigmas=[float(x) for x in args.sigmas.split(',')]
    ds=GraspLabelDataset(args.root,args.manifest,args.split)
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    records={sigma:{} for sigma in sigmas}
    with torch.inference_mode():
        for sample in ds:
            key,scene=sample['key'],sample['scene_id']
            f=torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True)
            patch=torch.load(cache/(scene+'.dino.pt'),map_location='cpu',weights_only=True)
            pred=model(patch.float()[None].to(args.device),f['z'].float()[None].to(args.device),
                       f['box'].float()[None].to(args.device))
            for sigma in sigmas:
                score=smooth_score(pred['target_score'],sigma)
                if sigma==0:assert torch.equal(score,pred['target_score'])
                g=decode_top1({**pred,'target_score':score},min_wh=(20,5))[0].cpu()
                scale,left,top=f['transform']
                g[0]=(g[0]-left)/scale;g[1]=(g[1]-top)/scale;g[2:4]/=scale
                grasp=g.tolist();iou,ok25,ok50=assess(grasp,sample['grasp'])
                records[sigma][key]={'key':key,'scene_id':scene,'prompt':sample['prompt'],
                                     'prediction':grasp,'max_iou':iou,'success_25':ok25,'success_50':ok50}
    summaries=[]
    for sigma,data in records.items():
        summary={'sigma_grid_cells':sigma,'prompts':len(data),'scenes':len({r['scene_id'] for r in data.values()}),
                 'success_25':sum(r['success_25'] for r in data.values())/len(data),
                 'success_50':sum(r['success_50'] for r in data.values())/len(data),
                 'mean_iou':sum(r['max_iou'] for r in data.values())/len(data),
                 **paired_summary(data,pairs)}
        summaries.append(summary)
        with (out/f'sigma_{sigma:g}.jsonl').open('w') as f:
            for row in data.values():f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (out/'smoothing_sweep.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader();writer.writerows(summaries)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--split',default='val')
    p.add_argument('--sigmas',default='0,0.5,1,1.5,2,3')
    p.add_argument('--output',default='runs/smoothing_o0_val')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
