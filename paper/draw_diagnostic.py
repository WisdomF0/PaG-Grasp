"""Validation-only failure example for the short paper."""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from PIL import Image
from pag_grasp.model import PaGGraspHeads

rows=[json.loads(x) for x in open('runs/diagnostics_val_baseline.jsonl')]
r=next(r for r in rows if 'apple on its seeds' in r['prompt_a'].lower() and 'banana on its peel' in r['prompt_b'].lower())
ck=torch.load('runs/baseline_1000_nomask/best.pt',weights_only=True)
model=PaGGraspHeads(ck['z_dim']).cuda().eval();model.load_state_dict(ck['model'])
cache=Path('runs/features_1000')
img=Image.open(Path('/home/fyh/data/grasp-anything/image')/(r['scene_id']+'.jpg')).convert('RGB')
patch=torch.load(cache/(r['scene_id']+'.dino.pt'),weights_only=True).float()[None].cuda()
fig,ax=plt.subplots(2,2,figsize=(3.25,2.15))
for row,(key,prompt,point,grasp,box) in enumerate([
(r['a'],'apple',r['point_a'],r['pred_a'],r['florence_box_a']),
(r['b'],'banana',r['point_b'],r['pred_b'],r['florence_box_b'])]):
 f=torch.load(cache/(key+'.pt'),weights_only=True)
 with torch.inference_mode():p=model(patch,f['z'].float()[None].cuda(),f['box'].float()[None].cuda())
 sc,left,top=f['transform'];box=[(box[0]-left)/sc,(box[1]-top)/sc,(box[2]-box[0])/sc,(box[3]-box[1])/sc]
 a=ax[row,0];a.imshow(img);a.scatter([point[0]],[point[1]],marker='x',c='lime',s=12)
 a.add_patch(patches.Rectangle(box[:2],box[2],box[3],fill=False,edgecolor='cyan',linewidth=1))
 x,y,w,h,t=grasp;c,s=math.cos(t),math.sin(t)
 pts=[(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]
 a.add_patch(patches.Polygon(pts,closed=True,fill=False,edgecolor='red',linewidth=1))
 ax[row,1].imshow(p['raw_part_logits'][0,0].cpu(),cmap='magma',extent=[0,416,416,0])
 ax[row,1].scatter([point[0]],[point[1]],marker='x',c='cyan',s=12)
 for col in range(2):ax[row,col].set_xticks([]);ax[row,col].set_yticks([])
 ax[row,0].set_ylabel(prompt,fontsize=7)
ax[0,0].set_title('Image + box + grasp',fontsize=7)
ax[0,1].set_title('Pre-prior logits',fontsize=7)
fig.subplots_adjust(wspace=.02,hspace=.03,left=.12,right=.99,top=.88,bottom=.01)
fig.savefig('paper/diagnostic.pdf')
