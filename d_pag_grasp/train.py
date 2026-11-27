"""Equal-step E0 fixed / E1 deformable / E2 deformable+depth training."""
import argparse
import json
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from d_pag_grasp.data import FeatureDataset,collate
from d_pag_grasp.loss import grasp_loss,depth_loss
from d_pag_grasp.model import DPaGGrasp,AuxiliaryDepthHead


def run(args):
    torch.manual_seed(args.seed);random.seed(args.seed)
    device=torch.device(args.device)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    (output/'config.json').write_text(json.dumps(vars(args),indent=2))
    train=FeatureDataset(args.root,args.manifest,args.features,'train',args.depth if args.depth_weight else None)
    val=FeatureDataset(args.root,args.manifest,args.features,'val',args.depth if args.depth_weight else None)
    if not train or not val:raise ValueError('train and val splits required')
    sample=train[0]
    model=DPaGGrasp(z_dim=len(sample['z']),dynamic=args.dynamic).to(device)
    depth_head=AuxiliaryDepthHead().to(device) if args.depth_weight else None
    params=list(model.parameters())+(list(depth_head.parameters()) if depth_head else [])
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps)
    scaler=torch.amp.GradScaler('cuda',enabled=args.amp and device.type=='cuda')
    loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate,num_workers=0,
                      generator=torch.Generator().manual_seed(args.seed))
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,collate_fn=collate,num_workers=0)
    iterator=iter(loader);best=float('inf')
    with (output/'history.jsonl').open('w') as log:
        for step in range(1,args.steps+1):
            try:batch=next(iterator)
            except StopIteration:iterator=iter(loader);batch=next(iterator)
            model.train()
            if depth_head:depth_head.train()
            patch=batch['patch'].to(device);z=batch['z'].to(device);box=batch['box'].to(device)
            with torch.autocast(device_type=device.type,enabled=args.amp and device.type=='cuda'):
                preds,features=model(patch,z,box,return_features=True)
            with torch.autocast(device_type=device.type,enabled=False):
                lg=grasp_loss(preds,batch['gt'])
                ld=depth_loss(depth_head(features.float()),batch['depth'].to(device)) if depth_head else lg*0
                loss=lg+args.depth_weight*ld
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            grad=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(grad):raise RuntimeError(f'nonfinite gradient at step {step}')
            scaler.step(optimizer);scaler.update();scheduler.step()
            if step==1 or step%args.log_every==0:
                print(json.dumps({'step':step,'grasp':float(lg),'depth':float(ld),'total':float(loss),'grad_norm':float(grad)}),flush=True)
            if step%args.val_every==0 or step==args.steps:
                model.eval()
                if depth_head:depth_head.eval()
                total=0.;count=0
                with torch.inference_mode():
                    for vb in val_loader:
                        with torch.autocast(device_type=device.type,enabled=args.amp and device.type=='cuda'):
                            vo,vf=model(vb['patch'].to(device),vb['z'].to(device),vb['box'].to(device),True)
                        vg=grasp_loss(vo,vb['gt'])
                        vd=depth_loss(depth_head(vf.float()),vb['depth'].to(device)) if depth_head else vg*0
                        total+=float(vg+args.depth_weight*vd)*len(vb['gt']);count+=len(vb['gt'])
                avg=total/count
                record={'step':step,'val_loss':avg,'samples':count}
                print(json.dumps(record),flush=True);log.write(json.dumps(record)+'\n');log.flush()
                if avg<best:
                    best=avg
                    torch.save({'model':model.state_dict(),'z_dim':len(sample['z']),'dynamic':args.dynamic,
                                'step':step,'init_wh':(130.88876342773438/416,33.624881744384766/416)},output/'best.pt')
                    if depth_head:torch.save(depth_head.state_dict(),output/'depth_head_train_only.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data');p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000');p.add_argument('--depth')
    p.add_argument('--output',required=True);p.add_argument('--dynamic',action='store_true')
    p.add_argument('--depth-weight',type=float,default=0.);p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--val-every',type=int,default=500);p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--amp',action='store_true')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.depth_weight and not a.depth:raise ValueError('--depth required when --depth-weight > 0')
    run(a)
