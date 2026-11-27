"""Measure the training-only depth gradient relative to dense grasp gradients."""
import argparse
import json
from pathlib import Path

import torch

from pag_grasp.data import GraspDataset
from pag_grasp.depth import AuxiliaryDepthHead,depth_loss
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.train import prepare


def run(args):
    checkpoint=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    model=PaGGraspHeads(checkpoint['z_dim']).to(args.device).eval()
    model.load_state_dict(checkpoint['model'])
    head=AuxiliaryDepthHead().to(args.device).eval()
    head.load_state_dict(torch.load(args.head,weights_only=True,map_location='cpu'))
    data=GraspDataset(args.root,args.manifest,'train');cache=Path(args.features)
    measurements=[];params=list(model.adapter.parameters())
    for batch_index in range(args.batches):
        samples=[data[i] for i in range(batch_index*args.batch_size,(batch_index+1)*args.batch_size)]
        prepared=[prepare(sample,cache) for sample in samples]
        patches=torch.stack([x[0] for x in prepared]).to(args.device)
        z=torch.stack([x[1] for x in prepared]).to(args.device)
        boxes=torch.stack([x[2] for x in prepared]).to(args.device)
        prediction,feature=model(patches,z,boxes,return_features=True)
        losses=[]
        for j,row in enumerate(prepared):
            one={k:v[j:j+1].float() for k,v in prediction.items()}
            grasp,_=sample_loss(one,row[4],row[3],(448,448),weights=(0.,2.))
            losses.append(grasp)
        grasp=torch.stack(losses).mean()
        targets=torch.stack([torch.load(Path(args.depth)/(s['scene_id']+'.depth.pt'),
                                     weights_only=True)['depth'].float() for s in samples])[:,None].to(args.device)
        depth=depth_loss(head(feature),targets)
        ga=torch.autograd.grad(grasp,params,retain_graph=True)
        gd=torch.autograd.grad(depth,params)
        a=torch.cat([g.flatten() for g in ga]);b=torch.cat([g.flatten() for g in gd])
        na,nb=float(a.norm()),float(b.norm())
        measurements.append({'batch':batch_index,'grasp_gradient_norm':na,'depth_gradient_norm':nb,
                             'weighted_depth_over_grasp':args.depth_weight*nb/max(na,1e-12),
                             'cosine':float(torch.nn.functional.cosine_similarity(a[None],b[None]))})
    result={'checkpoint':args.checkpoint,'weight':args.depth_weight,'batches':measurements,
            'mean_weighted_ratio':sum(x['weighted_depth_over_grasp'] for x in measurements)/len(measurements),
            'mean_cosine':sum(x['cosine'] for x in measurements)/len(measurements)}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--depth',default='runs/depth_1000')
    p.add_argument('--checkpoint',default='runs/dense_long_o1_depth001/best.pt')
    p.add_argument('--head',default='runs/dense_long_o1_depth001/depth_head_train_only.pt')
    p.add_argument('--depth-weight',type=float,default=.01)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--batches',type=int,default=5)
    p.add_argument('--device',default='cuda');p.add_argument('--output',default='reports/dense_depth_gradient_measurements.json')
    run(p.parse_args())
