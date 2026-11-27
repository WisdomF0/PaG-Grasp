"""Train PaG-Grasp heads from frozen feature caches."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from pag_grasp.data import GraspDataset,GraspLabelDataset
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.depth import AuxiliaryDepthHead, depth_loss


def prepare(sample, cache):
    key, scene = sample['key'], sample['scene_id']
    feat = torch.load(cache / (key+'.pt'), map_location='cpu', weights_only=True)
    patch = torch.load(cache / (scene+'.dino.pt'), map_location='cpu', weights_only=True)
    scale,left,top = feat['transform']
    gt = sample['grasp'].clone()
    gt[:,1:3] = gt[:,1:3]*scale + torch.tensor([left,top])
    gt[:,3:5] *= scale
    h,w = sample['original_hw']
    mh,mw = round(h*scale),round(w*scale)
    canvas = torch.zeros(448,448)
    if 'mask' in sample:
        mask = F.interpolate(torch.as_tensor(sample['mask'])[None,None].float(),size=(mh,mw),mode='nearest')[0,0]
        canvas[top:top+mh,left:left+mw] = mask
    return patch.float(),feat['z'].float(),feat['box'].float(),gt,canvas


def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    dataset = GraspDataset if args.mask_weight else GraspLabelDataset
    train = dataset(args.root,args.manifest,'train')
    val = dataset(args.root,args.manifest,'val')
    if not train: raise ValueError('training split empty')
    cache = Path(args.features)
    first = torch.load(cache/(train.rows[0]['key']+'.pt'),map_location='cpu',weights_only=True)
    model = PaGGraspHeads(len(first['z'])).to(device)
    depth_cache = Path(args.depth_cache) if args.depth_weight else None
    depth_head = AuxiliaryDepthHead().to(device) if depth_cache else None
    params = list(model.parameters()) + (list(depth_head.parameters()) if depth_head else [])
    optim = torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim,args.epochs)
    scaler = torch.amp.GradScaler('cuda',enabled=args.amp and device.type=='cuda')
    best = float('inf')
    with (out/'history.jsonl').open('w') as log:
        for epoch in range(args.epochs):
            for split,ds in [('train',train),('val',val)]:
                model.train(split=='train')
                if depth_head:depth_head.train(split=='train')
                indices = list(range(len(ds)))
                if split=='train':random.shuffle(indices)
                if args.max_samples:indices=indices[:args.max_samples]
                total=0.;grasp_total=0.;depth_total=0.;count=0
                for start in range(0,len(indices),args.batch_size):
                    samples=[ds[i] for i in indices[start:start+args.batch_size]]
                    examples=[prepare(s,cache) for s in samples]
                    patches=torch.stack([e[0] for e in examples]).to(device)
                    z=torch.stack([e[1] for e in examples]).to(device)
                    box=torch.stack([e[2] for e in examples]).to(device)
                    if args.disable_language:
                        z.zero_(); box.fill_(-1)
                    with torch.set_grad_enabled(split=='train'):
                        with torch.autocast(device_type=device.type,enabled=args.amp and device.type=='cuda'):
                            if depth_head:
                                pred,visual_features=model(patches,z,box,return_features=True)
                            else:
                                pred=model(patches,z,box)
                        with torch.autocast(device_type=device.type,enabled=False):
                            losses=[]
                            for j,e in enumerate(examples):
                                single={k:v[j:j+1].float() for k,v in pred.items()}
                                loss,_=sample_loss(single,e[4],e[3],(448,448),weights=(args.mask_weight,2.))
                                losses.append(loss)
                            grasp=torch.stack(losses).mean()
                            if depth_head:
                                targets=torch.stack([torch.load(depth_cache/(s['scene_id']+'.depth.pt'),
                                           map_location='cpu',weights_only=True)['depth'].float() for s in samples])
                                depth=depth_loss(depth_head(visual_features.float()),targets[:,None].to(device))
                            else:
                                depth=grasp*0
                            loss=grasp+args.depth_weight*depth if depth_head else grasp
                        if split=='train':
                            optim.zero_grad(set_to_none=True)
                            scaler.scale(loss).backward()
                            scaler.unscale_(optim)
                            torch.nn.utils.clip_grad_norm_(params,1.)
                            scaler.step(optim);scaler.update()
                    total+=loss.item()*len(examples)
                    grasp_total+=grasp.item()*len(examples)
                    depth_total+=depth.item()*len(examples)
                    count+=len(examples)
                avg=total/count if count else float('nan')
                grasp_avg=grasp_total/count if count else float('nan')
                record={'epoch':epoch,'split':split,'loss':avg,'grasp_loss':grasp_avg,
                        'depth_loss':depth_total/count if count else float('nan'),'samples':count}
                print(json.dumps(record),flush=True)
                log.write(json.dumps(record)+'\n');log.flush()
                if split=='val' and args.save_each_epoch:
                    torch.save({'model':model.state_dict(),'z_dim':len(first['z']),'epoch':epoch},out/f'epoch_{epoch:02d}.pt')
                if (split=='val' and count and grasp_avg<best) or (split=='train' and not val):
                    best=grasp_avg
                    torch.save({'model':model.state_dict(),'z_dim':len(first['z']),'epoch':epoch},out/'best.pt')
                    if depth_head:torch.save(depth_head.state_dict(),out/'depth_head_train_only.pt')
            scheduler.step()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data');p.add_argument('--manifest',default='runs/manifest.jsonl')
    p.add_argument('--features',default='runs/features');p.add_argument('--output',default='runs/baseline')
    p.add_argument('--epochs',type=int,default=15);p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-samples',type=int,default=0)
    p.add_argument('--amp',action='store_true')
    p.add_argument('--mask-weight',type=float,default=1.)
    p.add_argument('--depth-cache',help='Offline scene-wise relative-depth targets, used only in training')
    p.add_argument('--depth-weight',type=float,default=0.)
    p.add_argument('--save-each-epoch',action='store_true')
    p.add_argument('--disable-language',action='store_true')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    if args.depth_weight and not args.depth_cache:raise ValueError('--depth-cache required when --depth-weight > 0')
    run(args)
