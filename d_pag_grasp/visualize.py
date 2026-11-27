"""Plot grounded boxes, selected grasp rectangles, and deformable sampling sites."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from d_pag_grasp.data import FeatureDataset
from d_pag_grasp.model import DPaGGrasp,decode_top1
from pag_grasp.evaluate import rotated_iou


def corners(g):
    x,y,w,h,t=g[:5]
    offsets=np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2],[-w/2,-h/2]])
    rot=np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])
    return offsets@rot.T+np.array([x,y])


def visualize(args):
    ds=FeatureDataset(args.root,args.manifest,args.features,args.split)
    index={r['key']:i for i,r in enumerate(ds.rows)}
    keys=args.keys
    if not keys:
        pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
        predictions={name:{r['key']:r for r in map(json.loads,Path(path).read_text().splitlines())}
                     for name,path in [('E1',args.pred_e1),('E2',args.pred_e2)]}
        chosen=next((p for p in pairs if predictions['E1'][p['a']]['success_25']
                     and predictions['E1'][p['b']]['success_25']
                     and not (predictions['E2'][p['a']]['success_25']
                              and predictions['E2'][p['b']]['success_25'])),pairs[0])
        keys=[chosen['a'],chosen['b']]
    models={}
    for name,path in [('E0',args.e0),('E1',args.e1),('E2',args.e2)]:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        model=DPaGGrasp(z_dim=ck['z_dim'],dynamic=ck['dynamic'],init_wh=ck['init_wh']).eval()
        model.load_state_dict(ck['model']);models[name]=model
    fig,axes=plt.subplots(len(keys),4,figsize=(16,4.2*len(keys)),squeeze=False)
    for row,key in enumerate(keys):
        sample=ds[index[key]];image=np.asarray(Image.open(Path(args.root)/'grasp-anything/image'/(sample['scene_id']+'.jpg')).convert('RGB'))
        scale,left,top=sample['transform']
        gt=sample['gt'].clone()
        gt[:,1]=(gt[:,1]-left)/scale;gt[:,2]=(gt[:,2]-top)/scale;gt[:,3:5]/=scale
        output={}
        with torch.inference_mode():
            for name,model in models.items():
                o=model(sample['patch'][None],sample['z'][None],sample['box'][None])
                output[name]=(o,decode_top1(o,transform=sample['transform'])[0].tolist())
        box=sample['box'].tolist()
        if box[0]>=0:
            box=[(box[0]-left)/scale,(box[1]-top)/scale,(box[2]-left)/scale,(box[3]-top)/scale]
        for col,name in enumerate(['Florence','E0','E1','E2']):
            ax=axes[row,col];ax.imshow(image);ax.set_xlim(0,image.shape[1]);ax.set_ylim(image.shape[0],0)
            ax.set_title(f'{name}: {sample["prompt"][:42]}',fontsize=10);ax.axis('off')
            if box[0]>=0:
                ax.plot([box[0],box[2],box[2],box[0],box[0]],
                        [box[1],box[1],box[3],box[3],box[1]],color='yellow',lw=1.4)
            if name=='Florence':continue
            outputs,pred=output[name]
            gt_list=[[v[1],v[2],v[3],v[4],math.radians(v[5])] for v in gt.tolist()]
            if gt_list:
                closest=max(gt_list,key=lambda g:rotated_iou(pred[:5],g))
                xy=corners(closest);ax.plot(xy[:,0],xy[:,1],color='lime',lw=1.6)
            xy=corners(pred);ax.plot(xy[:,0],xy[:,1],color='red',lw=2)
            grasps=outputs[-1]['grasps'][0]
            scores=outputs[-1]['confidence_logits'].sigmoid()[0]
            x,y,w,h,t=grasps.unbind(-1)
            ex=(w*t.cos().abs()+h*t.sin().abs())/2
            ey=(w*t.sin().abs()+h*t.cos().abs())/2
            valid=(w*448>=20)&(h*448>=5)&(x>=ex)&(x+ex<=1)&(y>=ey)&(y+ey<=1)
            idx=int(scores.masked_fill(~valid,-1).argmax() if valid.any() else scores.argmax())
            for layer,color in zip(outputs,['cyan','magenta']):
                pts=layer['sample_points'][0,idx].reshape(-1,2).numpy()
                ax.scatter((pts[:,0]*448-left)/scale,(pts[:,1]*448-top)/scale,
                           c=color,s=10,alpha=.65)
            ax.text(4,16,f'score={pred[-1]:.2f}',color='white',fontsize=9,
                    bbox=dict(facecolor='black',alpha=.6,pad=2))
    fig.tight_layout()
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,dpi=160);plt.close(fig)
    print(dest,'keys:',keys)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl');p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--split',default='val');p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--pred-e1',default='runs/dpag_e1/val.jsonl');p.add_argument('--pred-e2',default='runs/dpag_e2/val.jsonl')
    p.add_argument('--e0',default='runs/dpag_e0/best.pt');p.add_argument('--e1',default='runs/dpag_e1/best.pt')
    p.add_argument('--e2',default='runs/dpag_e2/best.pt');p.add_argument('--keys',nargs='*')
    p.add_argument('--output',default='runs/dpag_visualizations/paired_comparison.png')
    visualize(p.parse_args())
