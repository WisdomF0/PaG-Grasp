"""Measure grasp vs within-prompt pair gradient on the trainable semantic head."""
import json
from pathlib import Path

import torch

from pag_grasp.data import GraspLabelDataset
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.train import prepare
from pag_grasp.train_pair_v2 import region_rank_loss


def run():
    device='cuda'
    pairs=[json.loads(x) for x in Path('runs/pairs_train_strict_1000.jsonl').read_text().splitlines()[:8]]
    ds=GraspLabelDataset('/home/fyh/data','runs/manifest_1000.jsonl','train')
    lookup={r['key']:i for i,r in enumerate(ds.rows)}
    ck=torch.load('reports/backups/o0_best_original.pt',map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(device).eval();model.load_state_dict(ck['model'])
    params=list(model.part.parameters())
    cache=Path('runs/features_1000');rows=[]
    for pair in pairs:
        keys=[pair['a'],pair['b']]
        e=[prepare(ds[lookup[k]],cache) for k in keys]
        pred=model(torch.stack([v[0] for v in e]).to(device),torch.stack([v[1] for v in e]).to(device),
                   torch.stack([v[2] for v in e]).to(device))
        grasp=torch.stack([sample_loss({k:v[j:j+1] for k,v in pred.items()},e[j][4],e[j][3],
                                       (448,448),weights=(0.,2.))[0] for j in range(2)]).mean()
        scale,left,top=torch.load(cache/(keys[0]+'.pt'),map_location='cpu',weights_only=True)['transform']
        points=[torch.tensor([[(pair[k][0]*scale+left)*128/448,(pair[k][1]*scale+top)*128/448]],device=device)
                for k in ('point_a','point_b')]
        rank,margins=region_rank_loss(pred['raw_part_logits'][0:1],pred['raw_part_logits'][1:2],
                                      points[0],points[1])
        ggrasp=torch.autograd.grad(grasp,params,retain_graph=True)
        grank=torch.autograd.grad(rank,params)
        norm=lambda g:float(torch.sqrt(sum(x.square().sum() for x in g)))
        rows.append({'grasp':float(grasp),'rank':float(rank),'grasp_grad':norm(ggrasp),
                     'rank_grad':norm(grank),'ratio':norm(grank)/norm(ggrasp),
                     'margin_a':float(margins[0]),'margin_b':float(margins[1])})
    result={'samples':rows,'mean_ratio':sum(r['ratio'] for r in rows)/len(rows),
            'mean_rank_loss':sum(r['rank'] for r in rows)/len(rows)}
    Path('reports/pair_gradient_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'mean_ratio':result['mean_ratio'],'mean_rank_loss':result['mean_rank_loss']}))


if __name__=='__main__':run()
