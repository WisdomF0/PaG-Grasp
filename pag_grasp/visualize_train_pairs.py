"""Render verified train-only same-image pair masks and positive rectangles."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from pag_grasp.data import GraspDataset


def rectangle(ax,g,color='lime'):
    x,y,w,h,t=g;c,s=math.cos(t),math.sin(t)
    pts=[(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in
         [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]
    ax.add_patch(Polygon(pts,closed=True,fill=False,edgecolor=color,lw=1.5))


def run(args):
    ds=GraspDataset(args.root,args.manifest,'train')
    lookup={r['key']:i for i,r in enumerate(ds.rows)}
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    chosen=[];scenes=set()
    for p in pairs:
        if p['scene_id'] not in scenes:chosen.append(p);scenes.add(p['scene_id'])
        if len(chosen)>=args.count:break
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    index=[]
    for i,p in enumerate(chosen):
        fig,axes=plt.subplots(1,2,figsize=(10,5))
        for ax,key in zip(axes,(p['a'],p['b'])):
            s=ds[lookup[key]]
            ax.imshow(np.asarray(s['image']))
            ax.imshow(np.ma.masked_where(s['mask']==0,s['mask']),cmap='Greens',alpha=.3,vmin=0,vmax=1)
            for g in s['grasp'][:4,1:].tolist():rectangle(ax,[*g[:4],math.radians(g[4])])
            ax.set_title(s['prompt'],fontsize=8);ax.set_xticks([]);ax.set_yticks([])
        fig.tight_layout();path=out/f'{i:02d}_{p["scene_id"][:12]}.png'
        fig.savefig(path,dpi=110);plt.close(fig)
        index.append({'pair':p,'path':str(path)})
    (out/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print('saved',len(index),'train-only examples')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--pairs',default='runs/pairs_train_strict_1000.jsonl')
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--output',default='docs/logs/pair_v4/train_pair_examples')
    run(p.parse_args())
