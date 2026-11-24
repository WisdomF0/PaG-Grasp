"""Inspect Florence boxes, raw grounding, fused scores, and grasp predictions per prompt pair."""
import argparse
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from PIL import Image
from pag_grasp.model import PaGGraspHeads


def draw_rect(ax,g,color,lw=2):
    x,y,w,h,t=g;c,s=math.cos(t),math.sin(t)
    pts=[(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]
    ax.add_patch(patches.Polygon(pts,closed=True,fill=False,edgecolor=color,linewidth=lw))


def render(args):
    rows=[json.loads(x) for x in Path(args.diagnostics).read_text().splitlines()]
    conflict=sorted(rows,key=lambda r:-r['gt_max_rotated_iou'])[:2]
    semantic=[r for r in rows if r['a_box_hit'] and r['b_box_hit'] and (r['raw_margin_a']<=0 or r['raw_margin_b']<=0)]
    semantic=sorted(semantic,key=lambda r:r['raw_margin_a']+r['raw_margin_b'])[:2]
    fusion=[r for r in rows if r['raw_margin_a']>0 and r['raw_margin_b']>0 and (r['score_margin_a']<=0 or r['score_margin_b']<=0)][:2]
    successful=[r for r in rows if r['pred_success_a'] and r['pred_success_b']][:2]
    chosen=[('label_overlap',r) for r in conflict]+[('raw_failure',r) for r in semantic]+[('fusion_failure',r) for r in fusion]+[('success',r) for r in successful]
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for i,(kind,r) in enumerate(chosen):
        img=Image.open(Path(args.root)/'grasp-anything/image'/(r['scene_id']+'.jpg')).convert('RGB')
        patch=torch.load(cache/(r['scene_id']+'.dino.pt'),weights_only=True).float()[None].to(args.device)
        fig,axes=plt.subplots(2,3,figsize=(13,8))
        with torch.inference_mode():
            for row,(key,prompt,point,pred_grasp,box) in enumerate([
                (r['a'],r['prompt_a'],r['point_a'],r['pred_a'],r['florence_box_a']),
                (r['b'],r['prompt_b'],r['point_b'],r['pred_b'],r['florence_box_b'])]):
                f=torch.load(cache/(key+'.pt'),weights_only=True)
                pred=model(patch,f['z'].float()[None].to(args.device),f['box'].float()[None].to(args.device))
                scale,left,top=f['transform']
                axes[row,0].imshow(img);axes[row,0].scatter([point[0]],[point[1]],c='lime',s=50,marker='x')
                box_orig=[(box[0]-left)/scale,(box[1]-top)/scale,(box[2]-box[0])/scale,(box[3]-box[1])/scale]
                axes[row,0].add_patch(patches.Rectangle(box_orig[:2],*box_orig[2:],fill=False,edgecolor='cyan',linewidth=2))
                draw_rect(axes[row,0],pred_grasp,'red')
                axes[row,0].set_title(prompt,fontsize=9)
                for col,name in [(1,'raw_part_logits'),(2,'target_score')]:
                    m=pred[name][0,0].float().cpu().numpy()
                    axes[row,col].imshow(m,cmap='magma',extent=[0,416,416,0])
                    axes[row,col].scatter([point[0]],[point[1]],c='cyan',s=50,marker='x')
                    axes[row,col].set_title(name)
        fig.suptitle(f"{kind}: GT overlap {r['gt_max_rotated_iou']:.2f}; raw margins {r['raw_margin_a']:.2f},{r['raw_margin_b']:.2f}; successes {r['pred_success_a']},{r['pred_success_b']}")
        fig.tight_layout();fig.savefig(out/f'{i:02d}_{kind}.png',dpi=120);plt.close(fig)
    print('saved',len(chosen),'pair panels to',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data');p.add_argument('--features',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--diagnostics',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    render(p.parse_args())
