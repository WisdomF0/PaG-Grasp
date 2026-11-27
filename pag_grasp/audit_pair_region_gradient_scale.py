"""Measure pretraining pair/grasp semantic gradient ratios across train scenes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pag_grasp.data import GraspDataset
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.pair_region_loss import bidirectional_region_loss
from pag_grasp.pair_gt_score_loss import bidirectional_gt_score_loss
from pag_grasp.train import prepare


def run(args):
    ds=GraspDataset(args.root,args.manifest,'train')
    index={r['key']:i for i,r in enumerate(ds.rows)}
    chosen=[];scenes=set()
    for p in map(json.loads,Path(args.pairs).read_text().splitlines()):
        if p['scene_id'] not in scenes:chosen.append(p);scenes.add(p['scene_id'])
        if len(chosen)>=args.count:break
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    params=list(model.part.parameters());cache=Path(args.features)
    rows=[]
    for pair in chosen:
        e=[prepare(ds[index[pair[k]]],cache) for k in ('a','b')]
        pred=model(torch.stack([v[0] for v in e]).to(args.device),
                   torch.stack([v[1] for v in e]).to(args.device),
                   torch.stack([v[2] for v in e]).to(args.device))
        grasp=torch.stack([sample_loss({k:v[j:j+1] for k,v in pred.items()},e[j][4],e[j][3],
                                       (448,448),weights=(0.,2.))[0] for j in range(2)]).mean()
        if args.objective=='gt_fused_score':
            region,info=bidirectional_gt_score_loss(pred['target_score'][0:1],
                pred['target_score'][1:2],e[0][3],e[1][3])
        else:
            region,info=bidirectional_region_loss(pred['raw_part_logits'][0:1],
                pred['raw_part_logits'][1:2],e[0][4][None,None],e[1][4][None,None])
        if not info['valid']:continue
        g0=torch.autograd.grad(grasp,params,retain_graph=True)
        g1=torch.autograd.grad(region,params)
        norm=lambda grads:float(torch.sqrt(sum(x.square().sum() for x in grads)))
        a,b=norm(g0),norm(g1)
        rows.append({'scene_id':pair['scene_id'],'grasp_loss':float(grasp),
                     'pair_loss':float(region),'grasp_grad':a,'pair_grad':b,'ratio':b/a})
    ratios=np.array([r['ratio'] for r in rows])
    result={'pairs':len(rows),'mean_unweighted_ratio':float(ratios.mean()),
            'objective':args.objective,
            'median_unweighted_ratio':float(np.median(ratios)),
            'range_unweighted_ratio':[float(ratios.min()),float(ratios.max())],
            'weight_0.1_median_ratio':float(np.median(ratios)*.1),
            'weight_10_median_ratio':float(np.median(ratios)*10),
            'rows':rows}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--pairs',default='runs/pairs_train_strict_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--objective',choices=('mask_raw','gt_fused_score'),default='mask_raw')
    p.add_argument('--output',default='docs/logs/pair_v4/pair_gradient_scale.json')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
