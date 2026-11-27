"""Evaluate predicted rotated rectangles against every valid GT rectangle."""
import argparse
import json
import math
from pathlib import Path
import torch
from shapely.geometry import Polygon
from pag_grasp.data import GraspLabelDataset
from pag_grasp.model import PaGGraspHeads, decode_top1


def polygon(g):
    x,y,w,h,t=map(float,g)
    c,s=math.cos(t),math.sin(t)
    return Polygon([(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in
                    [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]])


def rotated_iou(a,b):
    pa,pb=polygon(a),polygon(b)
    if not pa.is_valid or not pb.is_valid: return 0.
    union=pa.union(pb).area
    return pa.intersection(pb).area/union if union>0 else 0.


def evaluate(args):
    device=torch.device(args.device)
    ds=GraspLabelDataset(args.root,args.manifest,args.split)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);records=[]
    with torch.inference_mode():
        for sample in ds:
            key=sample['key']; scene=sample['scene_id']
            f=torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True)
            patch=torch.load(cache/(scene+'.dino.pt'),map_location='cpu',weights_only=True)
            z=f['z'].float()[None].to(device);box=f['box'].float()[None].to(device)
            if args.disable_language:z.zero_();box.fill_(-1)
            pred=model(patch.float()[None].to(device),z,box)
            g=decode_top1(pred,min_wh=(20,5) if args.valid_rectangles else None)[0].cpu()
            scale,left,top=f['transform']
            g[0]=(g[0]-left)/scale;g[1]=(g[1]-top)/scale;g[2:4]/=scale
            gt=sample['grasp'][:,1:]
            ious=[rotated_iou(g.tolist(),[v[0],v[1],v[2],v[3],math.radians(v[4])]) for v in gt.tolist()]
            best=max(ious,default=0.)
            angle_errors=[abs((float(g[4])-math.radians(float(v[4]))+math.pi/2)%math.pi-math.pi/2) for v in gt]
            ok25=any(i>.25 and e<math.pi/6 for i,e in zip(ious,angle_errors))
            ok50=any(i>.5 and e<math.pi/6 for i,e in zip(ious,angle_errors))
            records.append({'key':key,'scene_id':scene,'prompt':sample['prompt'],'prediction':g.tolist(),
                            'max_iou':best,'min_angle_error_deg':math.degrees(min(angle_errors,default=math.pi/2)),
                            'success_25':ok25,'success_50':ok50})
            if args.max_samples and len(records)>=args.max_samples:break
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w') as h:
        for r in records:h.write(json.dumps(r,ensure_ascii=False)+'\n')
    n=max(1,len(records))
    print(json.dumps({'count':len(records),'mean_iou':sum(r['max_iou'] for r in records)/n,
                      'success_25':sum(r['success_25'] for r in records)/n,
                      'success_50':sum(r['success_50'] for r in records)/n},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data');p.add_argument('--manifest',default='runs/manifest.jsonl')
    p.add_argument('--features',default='runs/features');p.add_argument('--checkpoint',default='runs/baseline/best.pt')
    p.add_argument('--split',default='test');p.add_argument('--output',default='runs/eval.jsonl')
    p.add_argument('--max-samples',type=int,default=0);p.add_argument('--disable-language',action='store_true');p.add_argument('--valid-rectangles',action='store_true');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    evaluate(p.parse_args())
