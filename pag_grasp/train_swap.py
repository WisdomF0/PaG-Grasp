"""Stage 2: paired continuation from one checkpoint, with controllable swap weight."""
import argparse
import json
import random
from pathlib import Path
import torch
from pag_grasp.data import GraspDataset
from pag_grasp.train import prepare
from pag_grasp.loss import sample_loss, make_heatmap, heatmap_focal
from pag_grasp.model import PaGGraspHeads, paired_swap_loss


def run(args):
    torch.manual_seed(args.seed);random.seed(args.seed)
    device=torch.device(args.device);cache=Path(args.features)
    ds=GraspDataset(args.root,args.manifest,'train')
    index={r['key']:i for i,r in enumerate(ds.rows)}
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    pairs=[p for p in pairs if p['a'] in index and p['b'] in index]
    if not pairs:raise ValueError('no valid pairs')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(device);model.load_state_dict(ck['model'])
    optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    for epoch in range(args.epochs):
        random.shuffle(pairs);model.train();total=0.
        for pair in pairs:
            ea=prepare(ds[index[pair['a']]],cache)
            eb=prepare(ds[index[pair['b']]],cache)
            patch=ea[0][None].to(device)
            za=ea[1][None].to(device);zb=eb[1][None].to(device)
            ba=ea[2][None].to(device);bb=eb[2][None].to(device)
            pa=model(patch,za,ba);pb=model(patch,zb,bb)
            la,_=sample_loss(pa,ea[4],ea[3],(448,448),weights=(args.mask_weight,2.))
            lb,_=sample_loss(pb,eb[4],eb[3],(448,448),weights=(args.mask_weight,2.))
            # Source coordinates -> 128x128 grid coordinates; use the exact same image.
            scale,left,top=torch.load(cache/(pair['a']+'.pt'),map_location='cpu',weights_only=True)['transform']
            pts=[]
            for key in ('point_a','point_b'):
                x,y=pair[key];pts.append(torch.tensor([[(x*scale+left)*128/448,(y*scale+top)*128/448]],device=device))
            swap=paired_swap_loss(pa['raw_part_logits'],pb['raw_part_logits'],pts[0],pts[1])
            raw_loss=la*0
            if args.raw_score_weight:
                for pred,example in ((pa,ea),(pb,eb)):
                    heat=make_heatmap(example[3],(448,448),(128,128),device=device)
                    raw_score=torch.sigmoid(pred['raw_part_logits'][0,0])*pred['grasp_quality'][0,0]
                    raw_loss=raw_loss+heatmap_focal(raw_score,heat)/2
            loss=(la+lb)/2+args.swap_weight*swap+args.raw_score_weight*raw_loss
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step();total+=loss.item()
        print(json.dumps({'epoch':epoch,'pairs':len(pairs),'loss':total/len(pairs),'swap_weight':args.swap_weight,'raw_score_weight':args.raw_score_weight}),flush=True)
        torch.save({'model':model.state_dict(),'z_dim':ck['z_dim'],'epoch':epoch},out/'last.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data');p.add_argument('--manifest',default='runs/manifest.jsonl')
    p.add_argument('--features',default='runs/features');p.add_argument('--pairs',default='runs/pairs.jsonl')
    p.add_argument('--checkpoint',default='runs/baseline/best.pt');p.add_argument('--output',default='runs/swap')
    p.add_argument('--epochs',type=int,default=2);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--mask-weight',type=float,default=1.)
    p.add_argument('--raw-score-weight',type=float,default=0.)
    p.add_argument('--swap-weight',type=float,default=.2);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())
