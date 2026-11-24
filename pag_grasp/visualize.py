"""Render predictions and GT on original images, including failures."""
import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def corners(g):
    x,y,w,h,t=map(float,g);c,s=math.cos(t),math.sin(t)
    return [(x+dx*c-dy*s,y+dx*s+dy*c) for dx,dy in
            [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]


def render(args):
    rows=[json.loads(x) for x in Path(args.predictions).read_text().splitlines()]
    rows=sorted(rows,key=lambda r:r['max_iou'])
    chosen=rows[:args.count//2]+rows[-(args.count-args.count//2):]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(chosen):
        image=Image.open(Path(args.root)/'grasp-anything/image'/(r['scene_id']+'.jpg')).convert('RGB')
        draw=ImageDraw.Draw(image)
        gt=torch.load(Path(args.root)/'grasp-anything-pp/grasp_label_positive'/(r['key']+'.pt'),map_location='cpu',weights_only=True).reshape(-1,6)
        for g in gt[:20]:
            x,y,w,h,t=g[1:].tolist();pts=corners((x,y,w,h,math.radians(t)))
            draw.line(pts+[pts[0]],fill=(40,220,40),width=2)
        pts=corners(r['prediction']);draw.line(pts+[pts[0]],fill=(255,40,40),width=3)
        image.save(out/f'{i:03d}.jpg')
        (out/f'{i:03d}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print('saved',len(chosen),'images to',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--predictions',required=True);p.add_argument('--output',default='runs/visualizations')
    p.add_argument('--count',type=int,default=12)
    render(p.parse_args())
