"""Offline dense-guided query confidence calibration, with GT-free inference scores."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from d_pag_grasp.data import FeatureDataset
from d_pag_grasp.model import DPaGGrasp
from pag_grasp.model import PaGGraspHeads
from reports.query_diagnose import candidate_data
from reports.recompute_metrics import evaluate_grasp


def collect(args):
    device=torch.device(args.device)
    ck=torch.load(args.query_checkpoint,weights_only=True,map_location='cpu')
    query=DPaGGrasp(z_dim=ck['z_dim'],dynamic=ck['dynamic'],init_wh=ck['init_wh']).to(device).eval()
    query.load_state_dict(ck['model'])
    oc=torch.load(args.dense_checkpoint,weights_only=True,map_location='cpu')
    dense=PaGGraspHeads(oc['z_dim']).to(device).eval();dense.load_state_dict(oc['model'])
    ds=FeatureDataset(args.root,args.manifest,args.features,args.split)
    records=[]
    with torch.inference_mode():
        for sample in ds:
            patch=sample['patch'][None].to(device);z=sample['z'][None].to(device);box=sample['box'][None].to(device)
            qo=query(patch,z,box);do=dense(patch,z,box)
            candidates,conf,valid,allowed,selected=candidate_data(qo[-1],sample['transform'])
            centers=qo[-1]['center']
            grid=(centers*2-1).unsqueeze(2)
            dense_score=F.grid_sample(do['target_score'],grid,align_corners=False,
                                      mode='bilinear',padding_mode='border')[0,0,:,0].cpu()
            gt=sample['gt'].clone();scale,left,top=sample['transform']
            gt[:,1]=(gt[:,1]-left)/scale;gt[:,2]=(gt[:,2]-top)/scale;gt[:,3:5]/=scale
            success=[bool(evaluate_grasp(c.tolist(),gt)[1]) for c in candidates]
            records.append({'key':sample['key'],'scene_id':sample['scene_id'],'prompt':sample['prompt'],
                            'candidates':candidates.tolist(),'confidence':conf.tolist(),
                            'dense_score':dense_score.tolist(),'legal':allowed.tolist(),
                            'florence_box':sample['box'].tolist(),'transform':list(sample['transform']),
                            'candidate_success':success,'original_index':selected})
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('collected',len(records),'to',out)


def rank(record,alpha):
    conf=torch.tensor(record['confidence']).clamp_min(1e-6)
    semantic=torch.tensor(record['dense_score']).clamp_min(1e-6)
    legal=torch.tensor(record['legal'])
    score=conf.log()+alpha*semantic.log()
    return int(score.masked_fill(~legal,-torch.inf).argmax())


def summarize(args):
    rows=[json.loads(x) for x in Path(args.input).read_text().splitlines()]
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    scores={}
    for alpha in args.alphas:
        hits={r['key']:r['candidate_success'][rank(r,alpha)] for r in rows}
        success=sum(hits.values())/len(hits)
        paired=[hits[p['a']] and hits[p['b']] for p in pairs if p['a'] in hits and p['b'] in hits]
        scores[str(alpha)]={'success_25':success,'paired_success_25':sum(paired)/len(paired) if paired else None}
    print(json.dumps(scores,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('collect');c.add_argument('--root',default='/home/fyh/data')
    c.add_argument('--manifest',default='runs/manifest_1000.jsonl');c.add_argument('--features',default='runs/features_1000')
    c.add_argument('--split',default='val');c.add_argument('--device',default='cuda')
    c.add_argument('--query-checkpoint',default='runs/dpag_e1/best.pt')
    c.add_argument('--dense-checkpoint',default='reports/backups/o0_best_original.pt')
    c.add_argument('--output',required=True)
    s=sub.add_parser('summarize');s.add_argument('--input',required=True)
    s.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    s.add_argument('--alphas',nargs='+',type=float,default=[0,.25,.5,1.,2.,4.])
    args=p.parse_args()
    collect(args) if args.action=='collect' else summarize(args)
