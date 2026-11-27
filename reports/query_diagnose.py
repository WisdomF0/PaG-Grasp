"""GT-only offline diagnosis of all 16 grasp candidates and Florence anchors."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from d_pag_grasp.data import FeatureDataset
from d_pag_grasp.loss import gt_tensors
from d_pag_grasp.model import DPaGGrasp, anchors
from reports.recompute_metrics import evaluate_grasp


def candidate_data(final, transform):
    g=final['grasps'][0].detach().cpu()
    confidence=final['confidence_logits'][0].sigmoid().detach().cpu()
    x,y,w,h,t=g.unbind(-1)
    ex=(w*t.cos().abs()+h*t.sin().abs())/2
    ey=(w*t.sin().abs()+h*t.cos().abs())/2
    valid=(w*448>=20)&(h*448>=5)&(x>=ex)&(x+ex<=1)&(y>=ey)&(y+ey<=1)
    allowed=valid if valid.any() else torch.ones_like(valid)
    selected=int(confidence.masked_fill(~allowed,-1).argmax())
    scale,left,top=transform
    source=g.clone()
    source[:,0]=(source[:,0]*448-left)/scale
    source[:,1]=(source[:,1]*448-top)/scale
    source[:,2:4]*=448/scale
    return source,confidence,valid,allowed,selected


def run(args):
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=DPaGGrasp(z_dim=ck['z_dim'],dynamic=ck['dynamic'],init_wh=ck['init_wh']).to(args.device).eval()
    model.load_state_dict(ck['model'])
    ds=FeatureDataset(args.root,args.manifest,args.features,args.split)
    rows=[]
    with torch.inference_mode():
        for sample in ds:
            patch=sample['patch'][None].to(args.device)
            z=sample['z'][None].to(args.device)
            box=sample['box'][None].to(args.device)
            output=model(patch,z,box)
            candidates,conf,valid,allowed,selected=candidate_data(output[-1],sample['transform'])
            gt=sample['gt'].clone()
            scale,left,top=sample['transform']
            gt[:,1]=(gt[:,1]-left)/scale;gt[:,2]=(gt[:,2]-top)/scale;gt[:,3:5]/=scale
            success=np.array([evaluate_grasp(c.tolist(),gt)[1] for c in candidates],dtype=bool)
            legal_success=success&allowed.numpy()
            ranks=np.argsort(-conf.numpy())
            best_success_rank=min((int(np.where(ranks==i)[0][0])+1 for i in np.flatnonzero(legal_success)),default=0)
            target_p,target_lw,target_sc=gt_tensors(sample['gt'],torch.device('cpu')) if len(gt) else (None,None,None)
            matched=[]
            if target_p is not None and len(target_p):
                p=output[-1]['center'][0].cpu()
                lw=output[-1]['logwh'][0].cpu()
                sc=output[-1]['angle_vec'][0].cpu()
                cost=5*torch.cdist(p,target_p,p=1)+(lw[:,None]-target_lw[None]).abs().sum(-1)+1-(sc[:,None]*target_sc[None]).sum(-1)
                matched=list(map(int,linear_sum_assignment(cost.numpy())[0]))
            initial=anchors(sample['box'][None])[0].cpu().numpy()
            final_center=output[-1]['center'][0].cpu().numpy()
            gt_center=(sample['gt'][:,1:3]/448).numpy()
            if len(gt_center):
                initial_dist=float(np.linalg.norm(initial[:,None]-gt_center[None],axis=-1).min()*448)
                final_dist=float(np.linalg.norm(final_center[:,None]-gt_center[None],axis=-1).min()*448)
            else:initial_dist=final_dist=float('nan')
            b=sample['box'].numpy();box_valid=bool((b[:2]>=0).all() and (b[2:]>b[:2]).all())
            box_hit=bool(np.any((gt_center[:,0]*448>=b[0])&(gt_center[:,0]*448<=b[2])&
                                (gt_center[:,1]*448>=b[1])&(gt_center[:,1]*448<=b[3]))) if box_valid else False
            points=torch.cat([layer['sample_points'].flatten() for layer in output]).cpu()
            rows.append({'model':args.name,'key':sample['key'],'scene_id':sample['scene_id'],'prompt':sample['prompt'],
                         'top1_success':int(success[selected]),'oracle_legal_success':int(legal_success.any()),
                         'oracle_all_success':int(success.any()),'successful_candidates':int(legal_success.sum()),
                         'best_success_conf_rank':best_success_rank,'selected_index':selected,
                         'selected_confidence':float(conf[selected]),'matched_queries':len(matched),
                         'successful_matched_queries':int(success[matched].sum()) if matched else 0,
                         'successful_unmatched_queries':int(success.sum()-success[matched].sum()) if matched else int(success.sum()),
                         'valid_candidates':int(valid.sum()),'box_valid':int(box_valid),'box_hit_gt_center':int(box_hit),
                         'nearest_initial_gt_px':initial_dist,'nearest_final_gt_px':final_dist,
                         'sample_boundary_fraction':float(((points<=0)|(points>=1)).float().mean())})
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    n=len(rows)
    summary={'model':args.name,'prompts':n,'top1':sum(r['top1_success'] for r in rows)/n,
             'oracle_legal':sum(r['oracle_legal_success'] for r in rows)/n,
             'oracle_all':sum(r['oracle_all_success'] for r in rows)/n,
             'box_valid':sum(r['box_valid'] for r in rows)/n,
             'box_hit_conditional':sum(r['box_hit_gt_center'] for r in rows)/max(sum(r['box_valid'] for r in rows),1),
             'initial_nearest_median_px':float(np.nanmedian([r['nearest_initial_gt_px'] for r in rows])),
             'final_nearest_median_px':float(np.nanmedian([r['nearest_final_gt_px'] for r in rows])),
             'sampling_boundary_mean':float(np.mean([r['sample_boundary_fraction'] for r in rows]))}
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='/home/fyh/data')
    parser.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    parser.add_argument('--features',default='runs/features_1000')
    parser.add_argument('--split',default='val');parser.add_argument('--device',default='cuda')
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--name',required=True)
    parser.add_argument('--output',required=True)
    run(parser.parse_args())
