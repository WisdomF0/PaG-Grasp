"""Render GT overlay for manual verification of angle and rectangle convention."""
import argparse
import json
import math
from pathlib import Path
from PIL import ImageDraw
from pag_grasp.data import GraspDataset

p=argparse.ArgumentParser();p.add_argument('--manifest',default='runs/manifest.jsonl');p.add_argument('--root',default='/home/fyh/data');p.add_argument('--output',default='runs/inspect');p.add_argument('--split',default='train');p.add_argument('--count',type=int,default=30)
a=p.parse_args();ds=GraspDataset(a.root,a.manifest,a.split);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
for i in range(min(a.count,len(ds))):
    s=ds[i];im=s['image'].copy();overlay=im.copy();overlay.putalpha(255)
    import numpy as np
    from PIL import Image
    m=Image.fromarray((s['mask']*100).astype(np.uint8),'L')
    tint=Image.new('RGBA',im.size,(30,220,40,0));tint.putalpha(m)
    overlay=Image.alpha_composite(overlay.convert('RGBA'),tint)
    d=ImageDraw.Draw(overlay)
    for g in s['grasp'][:30]:
        _,x,y,w,h,t=g.tolist();r=math.radians(t);c=math.cos(r);sn=math.sin(r)
        pts=[(x+dx*c-dy*sn,y+dx*sn+dy*c) for dx,dy in [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]
        d.line(pts+[pts[0]],fill=(255,30,30),width=3)
    overlay.convert('RGB').save(out/f'{i:03d}.jpg')
    (out/f'{i:03d}.json').write_text(json.dumps({'key':s['key'],'prompt':s['prompt'],'grasp':s['grasp'].tolist()},indent=2))
print('saved',min(a.count,len(ds)),'overlays to',out)
