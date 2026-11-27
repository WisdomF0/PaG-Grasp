"""Audit cached relative-depth alignment on a deterministic scene sample."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from pag_grasp.features import canvas


def run(args):
    rows=[json.loads(x) for x in Path(args.manifest).read_text().splitlines() if json.loads(x)['split']=='train']
    scenes=sorted({r['scene_id'] for r in rows})
    rng=np.random.default_rng(args.seed)
    chosen=rng.choice(scenes,size=min(args.count,len(scenes)),replace=False)
    columns=8;fig,axes=plt.subplots(len(chosen)//columns+int(len(chosen)%columns>0),columns,figsize=(20,2.8*(len(chosen)//columns+int(len(chosen)%columns>0))))
    axes=np.asarray(axes).reshape(-1)
    for ax,scene in zip(axes,chosen):
        image=Image.open(Path(args.root)/'grasp-anything/image'/(scene+'.jpg')).convert('RGB')
        image,_=canvas(image)
        depth=torch.load(Path(args.depth)/(scene+'.depth.pt'),weights_only=True)['depth'].float().numpy()
        rgb=np.asarray(image.resize((96,96)))
        d=plt.get_cmap('magma')(np.clip((depth-np.percentile(depth,5))/(np.percentile(depth,95)-np.percentile(depth,5)+1e-6),0,1))[...,:3]
        d=(np.asarray(Image.fromarray(np.uint8(d*255)).resize((96,96)))).astype(np.uint8)
        ax.imshow(np.concatenate([rgb,d],axis=1));ax.set_title(scene[:8],fontsize=8);ax.axis('off')
    for ax in axes[len(chosen):]:ax.axis('off')
    fig.tight_layout();destination=Path(args.output);destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=130);plt.close(fig)
    print('saved',len(chosen),'scene RGB/depth pairs to',destination)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--depth',default='runs/depth_1000');p.add_argument('--count',type=int,default=40)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',default='runs/dense_depth_audit_40.png')
    run(p.parse_args())
