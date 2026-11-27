"""Controlled semantic-only continuation on verified same-image hard negatives.

The existing prompt-swap term is replaced by a within-prompt, pre-ROI region
ranking term. Geometry and adapter weights remain frozen in this first study.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from pag_grasp.data import GraspLabelDataset
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.train import prepare


def region_rank_loss(raw_a, raw_b, point_a, point_b, margin=.2, kernel=5):
    """Compare each prompt's mean raw logit at its own vs the other GT center."""
    if raw_a.shape != raw_b.shape or raw_a.ndim != 4 or raw_a.shape[1] != 1:
        raise ValueError('Expected two matching [B,1,H,W] logit maps')
    if not torch.isfinite(point_a).all() or not torch.isfinite(point_b).all():
        raise ValueError('Non-finite pair center')
    if kernel % 2 != 1 or kernel < 1:
        raise ValueError('Kernel must be odd and positive')
    _,_,h,w = raw_a.shape
    for pts in (point_a,point_b):
        if ((pts[:,0] < 0)|(pts[:,0] >= w)|(pts[:,1] < 0)|(pts[:,1] >= h)).any():
            raise ValueError('Pair center outside logit grid')
    means_a = F.avg_pool2d(raw_a, kernel, stride=1, padding=kernel//2)[:,0]
    means_b = F.avg_pool2d(raw_b, kernel, stride=1, padding=kernel//2)[:,0]
    ix = torch.arange(raw_a.shape[0],device=raw_a.device)
    xa,ya = point_a[:,0].long(),point_a[:,1].long()
    xb,yb = point_b[:,0].long(),point_b[:,1].long()
    delta_a = means_a[ix,ya,xa] - means_a[ix,yb,xb]
    delta_b = means_b[ix,yb,xb] - means_b[ix,ya,xa]
    return (F.softplus(margin-delta_a)+F.softplus(margin-delta_b)).mean(), \
           torch.stack((delta_a.mean(),delta_b.mean())).detach()


def run(args):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output);output.mkdir(parents=True,exist_ok=True)
    (output/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    ds = GraspLabelDataset(args.root,args.manifest,'train')
    index = {r['key']:i for i,r in enumerate(ds.rows)}
    pairs = [p for p in map(json.loads,Path(args.pairs).read_text().splitlines())
             if p['a'] in index and p['b'] in index]
    if not pairs: raise ValueError('No usable hard-negative pairs')
    if any(p['a'][:64] != p['b'][:64] or p['mask_iou'] >= .1 or
           p['max_gt_iou'] >= .1 or p['min_center_distance'] < 28 for p in pairs):
        raise ValueError('Pair audit failed')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device)
    model.load_state_dict(ck['model'])
    for name,param in model.named_parameters():param.requires_grad_(name.startswith('part.'))
    model.adapter.eval();model.geometry.eval();model.part.train()
    optim=torch.optim.AdamW(model.part.parameters(),lr=args.lr,weight_decay=.01)
    cache=Path(args.features)
    pair_count=0;random_count=0
    with (output/'history.jsonl').open('w') as log:
        for step in range(1,args.steps+1):
            use_pair = rng.random() < args.pair_sampling_ratio
            if use_pair:
                pair=pairs[rng.randrange(len(pairs))]
                keys=(pair['a'],pair['b']);pair_count+=1
            else:
                ia,ib=rng.sample(range(len(ds)),2)
                keys=(ds.rows[ia]['key'],ds.rows[ib]['key']);random_count+=1
            samples=[ds[index[k]] for k in keys]
            examples=[prepare(s,cache) for s in samples]
            patch=torch.stack([e[0] for e in examples]).to(args.device)
            z=torch.stack([e[1] for e in examples]).to(args.device)
            box=torch.stack([e[2] for e in examples]).to(args.device)
            pred=model(patch,z,box)
            grasp=[]
            for j,e in enumerate(examples):
                single={k:v[j:j+1] for k,v in pred.items()}
                loss,_=sample_loss(single,e[4],e[3],(448,448),weights=(0.,2.))
                grasp.append(loss)
            grasp_loss=torch.stack(grasp).mean()
            ranking=grasp_loss*0
            if use_pair and args.lambda_pair:
                scale,left,top=torch.load(cache/(keys[0]+'.pt'),map_location='cpu',weights_only=True)['transform']
                pts=[]
                for key in ('point_a','point_b'):
                    x,y=pair[key]
                    pts.append(torch.tensor([[(x*scale+left)*128/448,(y*scale+top)*128/448]],device=args.device))
                ranking,_=region_rank_loss(pred['raw_part_logits'][0:1],pred['raw_part_logits'][1:2],
                                            pts[0],pts[1],args.margin)
            loss=grasp_loss+args.lambda_pair*ranking
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.part.parameters(),1.)
            optim.step()
            if step % args.log_every == 0 or step in (1,args.steps):
                record={'step':step,'loss':float(loss.detach()),'grasp_loss':float(grasp_loss.detach()),
                        'pair_loss':float(ranking.detach()),'pair_steps':pair_count,
                        'random_steps':random_count}
                log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
            if step % args.save_every == 0 or step == args.steps:
                torch.save({'model':model.state_dict(),'z_dim':ck['z_dim'],'step':step},output/f'step_{step:04d}.pt')
    print(json.dumps({'eligible_pairs':len(pairs),'pair_steps':pair_count,'random_steps':random_count}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--pairs',default='runs/pairs_train_strict_1000.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--save-every',type=int,default=200)
    p.add_argument('--log-every',type=int,default=50)
    p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lambda-pair',type=float,default=0.)
    p.add_argument('--margin',type=float,default=.2)
    p.add_argument('--pair-sampling-ratio',type=float,default=.5)
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
