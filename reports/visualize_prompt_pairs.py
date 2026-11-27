"""Render same-scene prompt pairs with dense maps and all E1 query centers."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
import numpy as np
import torch

from d_pag_grasp.model import DPaGGrasp,anchors
from pag_grasp.data import GraspDataset
from pag_grasp.model import PaGGraspHeads


def rectangle(ax,g,color,lw=1.5):
    x,y,w,h,t=g[:5];c,s=math.cos(t),math.sin(t)
    points=np.array([(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in
                     [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]])
    ax.add_patch(Polygon(points,closed=True,fill=False,edgecolor=color,lw=lw))


def choose_pairs(pairs,old,e1,count):
    groups=[[],[],[],[]]
    for p in pairs:
        a,b=p['a'],p['b']
        if a not in old or b not in old or a not in e1 or b not in e1:continue
        o=old[a]['success_25'] and old[b]['success_25']
        q=e1[a]['success_25'] and e1[b]['success_25']
        groups[int(o)*2+int(q)].append(p)
    chosen=[];seen=set()
    while len(chosen)<count and any(groups):
        for group in groups:
            while group and group[0]['scene_id'] in seen:group.pop(0)
            if group and len(chosen)<count:
                p=group.pop(0);chosen.append(p);seen.add(p['scene_id'])
    return chosen


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    old={r['key']:r for r in map(json.loads,Path(args.old_predictions).read_text().splitlines())}
    e1={r['key']:r for r in map(json.loads,Path(args.e1_predictions).read_text().splitlines())}
    qdiag={r['key']:r for r in csv.DictReader(Path(args.query_diagnosis).open())}
    selected=choose_pairs(pairs,old,e1,args.count)
    ds=GraspDataset(args.root,args.manifest,'val');lookup={r['key']:i for i,r in enumerate(ds.rows)}
    dense_ck=torch.load(args.old_checkpoint,weights_only=True,map_location='cpu')
    dense=PaGGraspHeads(dense_ck['z_dim']).to(args.device).eval();dense.load_state_dict(dense_ck['model'])
    query_ck=torch.load(args.e1_checkpoint,weights_only=True,map_location='cpu')
    query=DPaGGrasp(z_dim=query_ck['z_dim'],dynamic=True,init_wh=query_ck['init_wh']).to(args.device).eval()
    query.load_state_dict(query_ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    index=[]
    with torch.inference_mode():
        for number,pair in enumerate(selected):
            fig,axes=plt.subplots(2,5,figsize=(16,6.5))
            cached=[]
            for row,key in enumerate((pair['a'],pair['b'])):
                sample=ds[lookup[key]]
                feat=torch.load(cache/(key+'.pt'),weights_only=True,map_location='cpu')
                cached.append(feat)
                patch=torch.load(cache/(sample['scene_id']+'.dino.pt'),weights_only=True,map_location='cpu').float()[None].to(args.device)
                z=feat['z'].float()[None].to(args.device);box=feat['box'].float()[None].to(args.device)
                dense_out=dense(patch,z,box)
                query_out=query(patch,z,box)
                scale,left,top=feat['transform']
                image=np.asarray(sample['image']);mask=sample['mask']
                ax=axes[row,0];ax.imshow(image)
                ax.imshow(np.ma.masked_where(mask==0,mask),cmap='Greens',alpha=.24,vmin=0,vmax=1)
                b=feat['box'].tolist()
                if b[0]>=0:
                    ax.add_patch(Rectangle(((b[0]-left)/scale,(b[1]-top)/scale),
                                           (b[2]-b[0])/scale,(b[3]-b[1])/scale,
                                           fill=False,edgecolor='yellow',lw=1.4))
                for g in sample['grasp'][:2,1:].tolist():
                    rectangle(ax,[*g[:4],math.radians(g[4])],'lime',1.1)
                rectangle(ax,old[key]['prediction'],'red',1.5)
                ax.set_title(f'{sample["prompt"][:43]}\nDense red, GT green',fontsize=8)
                for col,field in [(1,'part_prob'),(2,'grasp_quality'),(3,'target_score')]:
                    map_data=dense_out[field][0,0].float().cpu().numpy()
                    axes[row,col].imshow(map_data,cmap='magma',extent=(0,image.shape[1],image.shape[0],0))
                    axes[row,col].set_title(field,fontsize=9)
                ax=axes[row,4];ax.imshow(image)
                first=anchors(feat['box'][None])[0].numpy()
                final=query_out[-1]['center'][0].cpu().numpy()
                ax.scatter((first[:,0]*448-left)/scale,(first[:,1]*448-top)/scale,
                           c='deepskyblue',s=7,label='initial')
                ax.scatter((final[:,0]*448-left)/scale,(final[:,1]*448-top)/scale,
                           c='orange',s=12,label='final')
                k=int(qdiag[key]['selected_index'])
                for layer,color in zip(query_out,('cyan','magenta')):
                    points=layer['sample_points'][0,k].reshape(-1,2).cpu().numpy()
                    ax.scatter((points[:,0]*448-left)/scale,(points[:,1]*448-top)/scale,
                               c=color,s=5,alpha=.65)
                for g in sample['grasp'][:2,1:].tolist():
                    rectangle(ax,[*g[:4],math.radians(g[4])],'lime',1.1)
                rectangle(ax,e1[key]['prediction'],'red',1.5)
                ax.set_title(f'E1 queries; selected={k}; score={float(qdiag[key]["selected_confidence"]):.2f}',fontsize=8)
                for axis in axes[row]:axis.set_xticks([]);axis.set_yticks([])
            za,zb=(f['z'].float() for f in cached)
            cosine=float(torch.nn.functional.cosine_similarity(za[None],zb[None]))
            fig.suptitle(f"{number:02d} {pair['scene_id'][:12]}  z cosine={cosine:.4f}; "
                         f"Dense both={old[pair['a']]['success_25'] and old[pair['b']]['success_25']}; "
                         f"E1 both={e1[pair['a']]['success_25'] and e1[pair['b']]['success_25']}",fontsize=10)
            fig.tight_layout();path=out/f'{number:02d}_{pair["scene_id"][:12]}.png'
            fig.savefig(path,dpi=110);plt.close(fig)
            index.append({'scene_id':pair['scene_id'],'a':pair['a'],'b':pair['b'],'file':str(path),'z_cosine':cosine})
    (out/'index.json').write_text(json.dumps(index,indent=2))
    print('saved',len(index),'pairs to',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--old-predictions',default='reports/o0_val_corrected.jsonl')
    p.add_argument('--e1-predictions',default='runs/dpag_e1/val.jsonl')
    p.add_argument('--query-diagnosis',default='reports/query_e1_val.csv')
    p.add_argument('--old-checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--e1-checkpoint',default='runs/dpag_e1/best.pt')
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--output',default='reports/figures/prompt_pairs')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
