"""Measure real-train-batch gradients of implemented Dense loss terms."""
import argparse
import json
from pathlib import Path

import torch
from pag_grasp.data import GraspDataset
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads,paired_swap_loss
from pag_grasp.pair_region_loss import bidirectional_region_loss
from pag_grasp.train import prepare


def run(args):
    pair=json.loads(Path(args.pairs).read_text().splitlines()[0])
    ds=GraspDataset(args.root,args.manifest,'train')
    lookup={r['key']:i for i,r in enumerate(ds.rows)}
    examples=[prepare(ds[lookup[pair[k]]],Path(args.features)) for k in ('a','b')]
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).train();model.load_state_dict(ck['model'])
    patch=torch.stack([e[0] for e in examples]).to(args.device)
    z=torch.stack([e[1] for e in examples]).to(args.device)
    box=torch.stack([e[2] for e in examples]).to(args.device)
    pred=model(patch,z,box)
    def loss_at(mask_weight):
        return torch.stack([sample_loss({k:v[j:j+1] for k,v in pred.items()},examples[j][4],
                                        examples[j][3],(448,448),weights=(mask_weight,2.))[0]
                            for j in range(2)]).mean()
    base=loss_at(0.)
    mask_term=loss_at(1.)-base
    transform=torch.load(Path(args.features)/(pair['a']+'.pt'),weights_only=True)['transform']
    scale,left,top=transform
    points=[torch.tensor([[(pair[k][0]*scale+left)*128/448,
                           (pair[k][1]*scale+top)*128/448]],device=args.device)
            for k in ('point_a','point_b')]
    swap=paired_swap_loss(pred['raw_part_logits'][0:1],pred['raw_part_logits'][1:2],points[0],points[1])
    region,region_info=bidirectional_region_loss(pred['raw_part_logits'][0:1],
        pred['raw_part_logits'][1:2],examples[0][4][None,None],examples[1][4][None,None],
        valid_grasps_a=len(examples[0][3])>0,valid_grasps_b=len(examples[1][3])>0)
    names={'adapter':list(model.adapter.parameters()),'part':list(model.part.parameters()),
           'geometry':list(model.geometry.parameters())}
    params=[p for group in names.values() for p in group]
    def norms(loss):
        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        result={};start=0
        for name,group in names.items():
            values=grads[start:start+len(group)];start+=len(group)
            result[name]=float(torch.sqrt(sum((g.square().sum() for g in values if g is not None),
                                               torch.zeros((),device=args.device))))
        return result
    result={'checkpoint':args.checkpoint,'pair':pair,'baseline_mask_weight':0.0,
            'baseline_swap_weight':0.0,'baseline_depth_weight':0.0,
            'baseline_grasp_loss':float(base),'optional_mask_term':float(mask_term),
            'optional_existing_swap_loss':float(swap),
            'optional_v4_region_loss':float(region),'region_valid':region_info['valid'],
            'grad_norms':{'baseline_grasp':norms(base),'mask_if_enabled':norms(mask_term),
                          'swap_if_enabled':norms(swap),'v4_region_if_enabled':norms(region)},
            'cached_patch_requires_grad':bool(patch.requires_grad),
            'cached_florence_requires_grad':bool(z.requires_grad)}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['grad_norms'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--pairs',default='runs/pairs_train_strict_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--output',default='docs/logs/pair_v4/loss_gradient_audit.json')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
