"""Offline Depth Anything V2 Base pseudo-labels, never part of inference."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForDepthEstimation
from pag_grasp.features import canvas

MODEL='depth-anything/Depth-Anything-V2-Base-hf'

def normalize_depth(depth):
    d=depth.float()
    if not torch.isfinite(d).all():return None
    med=d.median();span=torch.quantile(d.flatten(),.95)-torch.quantile(d.flatten(),.05)
    if span<1e-6:return None
    return (d-med)/(span+1e-6)

def cache(args):
    device=torch.device(args.device)
    processor=AutoImageProcessor.from_pretrained(MODEL)
    model=AutoModelForDepthEstimation.from_pretrained(MODEL).eval().to(device)
    rows=[json.loads(x) for x in Path(args.manifest).read_text().splitlines()]
    scenes=sorted({r['scene_id'] for r in rows if r['split'] in ('train','val')})
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    for i,scene in enumerate(scenes):
        target=output/(scene+'.depth.pt')
        if target.exists():continue
        image=Image.open(Path(args.root)/'grasp-anything/image'/(scene+'.jpg')).convert('RGB')
        image,transform=canvas(image)
        inp=processor(images=image,return_tensors='pt')
        with torch.inference_mode():
            pred=model(**{k:v.to(device) for k,v in inp.items()}).predicted_depth[:,None]
            pred=F.interpolate(pred.float(),size=(448,448),mode='bicubic',align_corners=False)
            pred=F.interpolate(pred,size=(64,64),mode='bilinear',align_corners=False)[0,0].cpu()
            normalized=normalize_depth(pred)
        if normalized is None:
            print('invalid_depth',scene,flush=True);continue
        torch.save({'depth':normalized.half(),'transform':transform,'teacher':MODEL},target)
        if (i+1)%25==0:print(i+1,'/',len(scenes),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--output',default='runs/depth_1000')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    cache(p.parse_args())
