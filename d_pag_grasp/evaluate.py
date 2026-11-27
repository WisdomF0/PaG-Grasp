"""Evaluate all GT rectangles with the same IoU/angle rule as PaG-Grasp."""
import argparse
import json
import math
from pathlib import Path
import torch
from d_pag_grasp.data import FeatureDataset
from d_pag_grasp.model import DPaGGrasp,decode_top1
from pag_grasp.evaluate import rotated_iou


def evaluate(args):
    device=torch.device(args.device)
    ds=FeatureDataset(args.root,args.manifest,args.features,args.split)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=DPaGGrasp(z_dim=ck['z_dim'],dynamic=ck['dynamic'],init_wh=ck['init_wh']).to(device).eval()
    model.load_state_dict(ck['model'])
    records=[]
    with torch.inference_mode():
        for sample in ds:
            outputs=model(sample['patch'][None].to(device),sample['z'][None].to(device),sample['box'][None].to(device))
            g=decode_top1(outputs,transform=sample['transform'])[0].cpu().tolist()
            scale,left,top=sample['transform']
            gt=sample['gt'].clone()
            gt[:,1]=(gt[:,1]-left)/scale;gt[:,2]=(gt[:,2]-top)/scale;gt[:,3:5]/=scale
            ious=[rotated_iou(g[:5],[v[1],v[2],v[3],v[4],math.radians(v[5])]) for v in gt.tolist()]
            angles=[abs((g[4]-math.radians(float(v[5]))+math.pi/2)%math.pi-math.pi/2) for v in gt]
            success25=any(i>.25 and a<math.pi/6 for i,a in zip(ious,angles))
            success50=any(i>.5 and a<math.pi/6 for i,a in zip(ious,angles))
            records.append({'key':sample['key'],'scene_id':sample['scene_id'],'prompt':sample['prompt'],
                            'prediction':g,'max_iou':max(ious,default=0.),'success_25':success25,'success_50':success50})
            if args.max_samples and len(records)>=args.max_samples:break
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    n=max(len(records),1)
    print(json.dumps({'count':len(records),'mean_iou':sum(r['max_iou'] for r in records)/n,
                      'success_25':sum(r['success_25'] for r in records)/n,
                      'success_50':sum(r['success_50'] for r in records)/n},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl');p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--checkpoint',required=True);p.add_argument('--split',default='val')
    p.add_argument('--output',required=True);p.add_argument('--max-samples',type=int,default=0)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    evaluate(p.parse_args())
