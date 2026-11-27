"""Show first/later Florence boxes and prediction changes on validation images."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
from PIL import Image
import torch


def grasp(ax,g,color,label):
    x,y,w,h,t=g;c,s=math.cos(t),math.sin(t)
    points=[(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in
            [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]
    ax.add_patch(Polygon(points,closed=True,fill=False,edgecolor=color,lw=2,label=label))


def run(args):
    base={x['key']:x for x in map(json.loads,Path(args.baseline).read_text().splitlines())}
    alt={x['key']:x for x in map(json.loads,Path(args.candidate).read_text().splitlines())}
    boxes={x['key']:x for x in map(json.loads,Path(args.boxes).read_text().splitlines())}
    rescue=[k for k in base if not base[k]['success_25'] and alt[k]['success_25']]
    harm=[k for k in base if base[k]['success_25'] and not alt[k]['success_25']]
    changed=[k for k in base if base[k]['prediction']!=alt[k]['prediction'] and k not in rescue and k not in harm]
    chosen=[]
    for group in (rescue,harm,changed):
        chosen.extend(group[:args.count_per_group])
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    index=[];root=Path(args.root);cache=Path(args.features)
    for i,key in enumerate(chosen):
        scene=base[key]['scene_id']
        with Image.open(root/'grasp-anything/image'/(scene+'.jpg')) as im:image=im.convert('RGB').copy()
        gt=torch.load(root/'grasp-anything-pp/grasp_label_positive'/(key+'.pt'),weights_only=True).float().reshape(-1,6)
        feature=torch.load(cache/(key+'.pt'),weights_only=True)
        scale,left,top=feature['transform']
        fig,ax=plt.subplots(figsize=(6.5,6.5));ax.imshow(image)
        for g in gt[:4,1:].tolist():grasp(ax,[*g[:4],math.radians(g[4])],'lime','GT')
        grasp(ax,base[key]['prediction'],'red','first-box prediction')
        grasp(ax,alt[key]['prediction'],'magenta','candidate prediction')
        for j,b in enumerate(boxes[key]['boxes']):
            x1,y1,x2,y2=b
            ax.add_patch(Rectangle(((x1-left)/scale,(y1-top)/scale),(x2-x1)/scale,(y2-y1)/scale,
                                   fill=False,edgecolor='cyan' if j==0 else 'orange',lw=1.4,
                                   label='first Florence' if j==0 else ('later Florence' if j==1 else None)))
        ax.set_title(f"{base[key]['prompt'][:65]}\nbase={base[key]['success_25']} candidate={alt[key]['success_25']}",fontsize=9)
        ax.set_xticks([]);ax.set_yticks([]);ax.legend(loc='lower right',fontsize=6)
        path=out/f'{i:02d}_{key[-8:]}.png';fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)
        index.append({'key':key,'scene_id':scene,'path':str(path),
                      'baseline_success':base[key]['success_25'],'candidate_success':alt[key]['success_25']})
    (out/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print('rescued',len(rescue),'harmed',len(harm),'illustrated',len(index))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--boxes',default='runs/pair_v3_florence_boxes.jsonl')
    p.add_argument('--baseline',default='runs/pair_v3_box_rules_combined/first_box.jsonl')
    p.add_argument('--candidate',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--count-per-group',type=int,default=6)
    run(p.parse_args())
