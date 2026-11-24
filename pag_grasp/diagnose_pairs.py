"""Localize prompt-pair errors in cached Florence, raw grounding, fusion, and geometry."""
import argparse
import json
import math
from pathlib import Path
import torch
from pag_grasp.model import PaGGraspHeads, decode_top1
from pag_grasp.evaluate import rotated_iou


def cell(x,y,h=128,w=128):
    return max(0,min(w-1,int(x*w/448))),max(0,min(h-1,int(y*h/448)))


def map_value(t,pt):
    x,y=cell(*pt);return float(t[0,0,y,x])


def oracle_geometry(pred,gt,transform):
    """Best IoU if the center is forced to a GT center, keeping predicted local geometry."""
    scale,left,top=transform
    results=[]
    for g in gt:
        x,y,w,h,angle=g
        ix,iy=cell(x*scale+left,y*scale+top)
        width=float(pred['wh'][0,0,iy,ix])*448/128/scale
        height=float(pred['wh'][0,1,iy,ix])*448/128/scale
        theta=.5*math.atan2(float(pred['sin2'][0,0,iy,ix]),float(pred['cos2'][0,0,iy,ix]))
        candidate=[x,y,width,height,theta]
        results.append(rotated_iou(candidate,[x,y,w,h,math.radians(angle)]))
    return max(results,default=0.)


def run(args):
    device=torch.device(args.device);cache=Path(args.features)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(device).eval();model.load_state_dict(ck['model'])
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    manifest={r['key']:r for r in map(json.loads,Path(args.manifest).read_text().splitlines())}
    predictions={r['key']:r for r in map(json.loads,Path(args.predictions).read_text().splitlines())}
    root=Path(args.root);rows=[]
    with torch.inference_mode():
        for p in pairs:
            if p['a'] not in manifest or p['b'] not in manifest:continue
            fa=torch.load(cache/(p['a']+'.pt'),map_location='cpu',weights_only=True)
            fb=torch.load(cache/(p['b']+'.pt'),map_location='cpu',weights_only=True)
            patch=torch.load(cache/(p['scene_id']+'.dino.pt'),map_location='cpu',weights_only=True).float()[None].to(device)
            aa=model(patch,fa['z'].float()[None].to(device),fa['box'].float()[None].to(device))
            bb=model(patch,fb['z'].float()[None].to(device),fb['box'].float()[None].to(device))
            aa={k:v.cpu() for k,v in aa.items()};bb={k:v.cpu() for k,v in bb.items()}
            ga=torch.load(root/'grasp-anything-pp/grasp_label_positive'/(p['a']+'.pt'),weights_only=True).reshape(-1,6)[:,1:].tolist()
            gb=torch.load(root/'grasp-anything-pp/grasp_label_positive'/(p['b']+'.pt'),weights_only=True).reshape(-1,6)[:,1:].tolist()
            overlap=max((rotated_iou([*a[:4],math.radians(a[4])],[*b[:4],math.radians(b[4])]) for a in ga for b in gb),default=0.)
            scale,left,top=fa['transform']
            pa=((p['point_a'][0]*scale+left),(p['point_a'][1]*scale+top))
            pb=((p['point_b'][0]*scale+left),(p['point_b'][1]*scale+top))
            ra,rb=aa['raw_part_logits'],bb['raw_part_logits']
            sa,sb=aa['target_score'],bb['target_score']
            boxa=fa['box'].tolist();boxb=fb['box'].tolist()
            def hit(box,pt):return box[0]<=pt[0]<=box[2] and box[1]<=pt[1]<=box[3]
            metrics={
                'a_box_hit':hit(boxa,pa),'b_box_hit':hit(boxb,pb),
                'raw_margin_a':map_value(ra,pa)-map_value(rb,pa),
                'raw_margin_b':map_value(rb,pb)-map_value(ra,pb),
                'score_margin_a':map_value(sa,pa)-map_value(sb,pa),
                'score_margin_b':map_value(sb,pb)-map_value(sa,pb),
                'geometry_oracle_iou_a':oracle_geometry(aa,ga,fa['transform']),
                'geometry_oracle_iou_b':oracle_geometry(bb,gb,fb['transform']),
                'gt_max_rotated_iou':overlap,
                'pred_success_a':predictions[p['a']]['success_25'],
                'pred_success_b':predictions[p['b']]['success_25'],
                'pred_a':predictions[p['a']]['prediction'],'pred_b':predictions[p['b']]['prediction'],
                'florence_box_a':boxa,'florence_box_b':boxb,
                'z_cosine':float(torch.nn.functional.cosine_similarity(fa['z'].float()[None],fb['z'].float()[None]))}
            rows.append({**p,'prompt_a':manifest[p['a']]['prompt'],'prompt_b':manifest[p['b']]['prompt'],**metrics})
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    n=max(1,len(rows))
    def rate(key,condition=lambda x:x):return sum(condition(r[key]) for r in rows)/n
    print(json.dumps({'pairs':len(rows),'label_conflict_iou25':rate('gt_max_rotated_iou',lambda x:x>.25),
        'both_box_hit':sum(r['a_box_hit'] and r['b_box_hit'] for r in rows)/n,
        'both_raw_rank_correct':sum(r['raw_margin_a']>0 and r['raw_margin_b']>0 for r in rows)/n,
        'both_score_rank_correct':sum(r['score_margin_a']>0 and r['score_margin_b']>0 for r in rows)/n,
        'both_geometry_oracle_iou25':sum(r['geometry_oracle_iou_a']>.25 and r['geometry_oracle_iou_b']>.25 for r in rows)/n,
        'both_prediction_success':sum(r['pred_success_a'] and r['pred_success_b'] for r in rows)/n},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',required=True);p.add_argument('--features',required=True)
    p.add_argument('--pairs',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())
