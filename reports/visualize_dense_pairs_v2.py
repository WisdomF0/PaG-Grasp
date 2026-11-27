"""Render 100 fixed-validation pairs with RGB, GT, mask, Florence and Dense maps."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import torch

from pag_grasp.data import GraspDataset
from pag_grasp.model import PaGGraspHeads


def rectangle(ax,g,color):
    x,y,w,h,t=g
    c,s=math.cos(t),math.sin(t)
    xy=[(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in
        [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]
    ax.add_patch(Polygon(xy,closed=True,fill=False,edgecolor=color,lw=1.3))


def choose(pairs,preds,count):
    groups=defaultdict(list)
    for pair in pairs:
        if pair['a'] not in preds or pair['b'] not in preds:continue
        state=(int(preds[pair['a']]['success_25']),int(preds[pair['b']]['success_25']))
        groups[state].append(pair)
    selected=[];seen=set()
    while len(selected)<count and any(groups.values()):
        for state in ((0,0),(1,0),(0,1),(1,1)):
            group=groups[state]
            if not group:continue
            idx=next((i for i,p in enumerate(group) if p['scene_id'] not in seen),0)
            pair=group.pop(idx)
            selected.append((state,pair));seen.add(pair['scene_id'])
            if len(selected)==count:break
    return selected


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    preds={x['key']:x for x in map(json.loads,Path(args.predictions).read_text().splitlines())}
    selected=choose(pairs,preds,args.count)
    ds=GraspDataset(args.root,args.manifest,'val')
    lookup={r['key']:i for i,r in enumerate(ds.rows)}
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    index=[]
    with torch.inference_mode():
        for i,(state,pair) in enumerate(selected):
            fig,axes=plt.subplots(2,4,figsize=(13,6.8))
            for row,key in enumerate((pair['a'],pair['b'])):
                sample=ds[lookup[key]]
                feat=torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True)
                patch=torch.load(cache/(pair['scene_id']+'.dino.pt'),map_location='cpu',weights_only=True)
                pred=model(patch.float()[None].to(args.device),feat['z'].float()[None].to(args.device),
                           feat['box'].float()[None].to(args.device))
                image=np.asarray(sample['image']);h,w=image.shape[:2]
                ax=axes[row,0];ax.imshow(image)
                ax.imshow(np.ma.masked_where(sample['mask']==0,sample['mask']),cmap='Greens',alpha=.22,vmin=0,vmax=1)
                for g in sample['grasp'][:3,1:].tolist():
                    rectangle(ax,[*g[:4],math.radians(g[4])],'lime')
                rectangle(ax,preds[key]['prediction'],'red')
                scale,left,top=feat['transform'];box=feat['box'].tolist()
                if box[0]>=0 and box[2]>box[0] and box[3]>box[1]:
                    ax.add_patch(Rectangle(((box[0]-left)/scale,(box[1]-top)/scale),
                                           (box[2]-box[0])/scale,(box[3]-box[1])/scale,
                                           fill=False,edgecolor='cyan',lw=1.2))
                ax.set_title(f"{sample['prompt'][:44]}\nGT green; pred red; Florence cyan",fontsize=7)
                for col,field in ((1,'part_prob'),(2,'grasp_quality'),(3,'target_score')):
                    axes[row,col].imshow(pred[field][0,0].cpu(),cmap='magma',extent=(0,w,h,0))
                    axes[row,col].set_title(field,fontsize=8)
                for axis in axes[row]:axis.set_xticks([]);axis.set_yticks([])
            fig.suptitle(f"Pair {i:03d}; scene {pair['scene_id'][:12]}; A/B success={state}; mask IoU={pair['mask_iou']:.3f}",fontsize=9)
            fig.tight_layout()
            path=out/f'{i:03d}_{pair["scene_id"][:12]}.png'
            fig.savefig(path,dpi=100);plt.close(fig)
            index.append({'scene_id':pair['scene_id'],'a':pair['a'],'b':pair['b'],
                          'outcome':state,'path':str(path),'mask_iou':pair['mask_iou']})
            if (i+1)%20==0:print('rendered',i+1,flush=True)
    (out/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print('saved',len(index),'pairs across',len({x['scene_id'] for x in index}),'scenes')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--predictions',default='reports/o0_val_corrected.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--count',type=int,default=100)
    p.add_argument('--output',default='reports/visualizations_v2')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
