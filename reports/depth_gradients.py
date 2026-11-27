"""Compare E2 grasp and depth gradients on the same shared adapter."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from d_pag_grasp.data import FeatureDataset,collate
from d_pag_grasp.loss import grasp_loss,depth_loss
from d_pag_grasp.model import DPaGGrasp,AuxiliaryDepthHead


def run(args):
    ck=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    model=DPaGGrasp(z_dim=ck['z_dim'],dynamic=ck['dynamic'],init_wh=ck['init_wh']).to(args.device).eval()
    model.load_state_dict(ck['model'])
    head=AuxiliaryDepthHead().to(args.device).eval()
    head.load_state_dict(torch.load(args.head,weights_only=True,map_location='cpu'))
    ds=FeatureDataset(args.root,args.manifest,args.features,'train',args.depth)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,collate_fn=collate)
    params=list(model.adapter.parameters())
    measurements=[]
    for i,batch in enumerate(loader):
        if i>=args.batches:break
        outputs,features=model(batch['patch'].to(args.device),batch['z'].to(args.device),
                               batch['box'].to(args.device),return_features=True)
        lg=grasp_loss(outputs,batch['gt'])
        ld=depth_loss(head(features),batch['depth'].to(args.device))
        gg=torch.autograd.grad(lg,params,retain_graph=True,allow_unused=True)
        gd=torch.autograd.grad(ld,params,allow_unused=True)
        a=torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten() for g,p in zip(gg,params)])
        b=torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten() for g,p in zip(gd,params)])
        na,nb=float(a.norm()),float(b.norm())
        measurements.append({'batch':i,'grasp_gradient_norm':na,'depth_gradient_norm':nb,
                             'weighted_depth_over_grasp':args.weight*nb/max(na,1e-12),
                             'cosine':float(torch.nn.functional.cosine_similarity(a[None],b[None]))})
    out={'weight':args.weight,'batches':measurements,'mean_weighted_depth_over_grasp':
         sum(r['weighted_depth_over_grasp'] for r in measurements)/len(measurements),
         'mean_cosine':sum(r['cosine'] for r in measurements)/len(measurements)}
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl');p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--depth',default='runs/depth_1000')
    p.add_argument('--checkpoint',default='runs/dpag_e2/best.pt')
    p.add_argument('--head',default='runs/dpag_e2/depth_head_train_only.pt')
    p.add_argument('--weight',type=float,default=.1);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--batches',type=int,default=5);p.add_argument('--device',default='cuda')
    p.add_argument('--output',default='reports/depth_gradient_measurements.json')
    run(p.parse_args())
