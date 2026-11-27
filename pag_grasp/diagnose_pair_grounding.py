"""Audit prompt ranking and geometry on strict pairs without changing evaluation."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pag_grasp.data import GraspLabelDataset
from pag_grasp.evaluate import rotated_iou
from pag_grasp.model import PaGGraspHeads


def cell(point, transform, shape=(128,128)):
    scale,left,top=transform
    x=(point[0]*scale+left)*shape[1]/448
    y=(point[1]*scale+top)*shape[0]/448
    if not (0<=x<shape[1] and 0<=y<shape[0]):
        raise ValueError(f'GT point outside canvas grid: {point}')
    return int(x),int(y)


def value(t,point,transform):
    x,y=cell(point,transform,t.shape[-2:])
    return float(t[0,0,y,x])


def box_hit(box,point,transform):
    scale,left,top=transform
    x,y=point[0]*scale+left,point[1]*scale+top
    return bool(box[0]<=x<=box[2] and box[1]<=y<=box[3])


def geometry_oracle(pred,gt,transform):
    scale,_,_=transform
    best_iou=0.;best_success=False
    for row in gt.tolist():
        x,y,w,h,angle=map(float,row[1:])
        ix,iy=cell((x,y),transform,pred['wh'].shape[-2:])
        width=float(pred['wh'][0,0,iy,ix])*448/128/scale
        height=float(pred['wh'][0,1,iy,ix])*448/128/scale
        theta=.5*math.atan2(float(pred['sin2'][0,0,iy,ix]),float(pred['cos2'][0,0,iy,ix]))
        target=[x,y,w,h,math.radians(angle)]
        iou=rotated_iou([x,y,width,height,theta],target)
        error=abs((theta-target[4]+math.pi/2)%math.pi-math.pi/2)
        best_iou=max(best_iou,iou)
        best_success|=iou>.25 and error<math.pi/6
    return best_iou,bool(best_success)


def summarize(rows):
    def rate(group,field):return sum(bool(r[field]) for r in group)/len(group) if group else None
    strata={}
    for name,subset in [('all',rows),('both_boxes_hit',[r for r in rows if r['both_box_hit']]),
                        ('some_box_miss',[r for r in rows if not r['both_box_hit']])]:
        strata[name]={'pairs':len(subset),'scenes':len({r['scene_id'] for r in subset}),
                      'raw_both_rank':rate(subset,'raw_both_rank'),
                      'fused_both_rank':rate(subset,'fused_both_rank'),
                      'both_success':rate(subset,'pair_success'),
                      'both_geometry_iou25':rate(subset,'both_geometry_iou25'),
                      'both_geometry_full_success':rate(subset,'both_geometry_full_success')}
    return {'strata':strata,
            'first_box_selected_gt_both_hit':rate(rows,'both_box_hit'),
            'prediction_centers_within_10px':rate(rows,'pred_centers_within_10px'),
            'pair_outcomes':{state:sum(r['outcome']==state for r in rows)
                             for state in ('00','01','10','11')},
            'invalid_pair_point_count':sum(not r['point_matches_first_valid_gt'] for r in rows),
            'raw_margin_sign_counts':{'both_positive':sum(r['raw_both_rank'] for r in rows),
              'both_negative':sum(r['raw_margin_a']<0 and r['raw_margin_b']<0 for r in rows)}}


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    preds={r['key']:r for r in map(json.loads,Path(args.predictions).read_text().splitlines())}
    ds=GraspLabelDataset(args.root,args.manifest,'val')
    index={r['key']:i for i,r in enumerate(ds.rows)}
    groups=defaultdict(list)
    for p in pairs:groups[p['scene_id']].append(p)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    device=torch.device(args.device)
    model=PaGGraspHeads(ck['z_dim']).to(device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    records=[];map_dir=out/'sample_maps';map_dir.mkdir(exist_ok=True)
    with torch.inference_mode():
        for scene_num,(scene,scene_pairs) in enumerate(groups.items()):
            patch=torch.load(cache/(scene+'.dino.pt'),map_location='cpu',weights_only=True).float()[None].to(device)
            keys={k for p in scene_pairs for k in (p['a'],p['b'])}
            local={}
            for key in keys:
                f=torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True)
                sample=ds[index[key]]
                pred=model(patch,f['z'].float()[None].to(device),f['box'].float()[None].to(device))
                local[key]={'feature':f,'gt':sample['grasp'],
                            'pred':{k:v.cpu() for k,v in pred.items()}}
            for pair_num,p in enumerate(scene_pairs):
                a,b=p['a'],p['b'];la,lb=local[a],local[b]
                point_a,point_b=p['point_a'],p['point_b']
                ta,tb=la['feature']['transform'],lb['feature']['transform']
                aa,bb=la['pred'],lb['pred']
                raw_a=value(aa['raw_part_logits'],point_a,ta)-value(bb['raw_part_logits'],point_a,tb)
                raw_b=value(bb['raw_part_logits'],point_b,tb)-value(aa['raw_part_logits'],point_b,ta)
                fused_a=value(aa['target_score'],point_a,ta)-value(bb['target_score'],point_a,tb)
                fused_b=value(bb['target_score'],point_b,tb)-value(aa['target_score'],point_b,ta)
                geo_a,full_a=geometry_oracle(aa,la['gt'],ta)
                geo_b,full_b=geometry_oracle(bb,lb['gt'],tb)
                sa,sb=bool(preds[a]['success_25']),bool(preds[b]['success_25'])
                first_match=(len(la['gt'])>0 and len(lb['gt'])>0 and
                             np.allclose(la['gt'][0,1:3].tolist(),point_a,atol=1e-4) and
                             np.allclose(lb['gt'][0,1:3].tolist(),point_b,atol=1e-4))
                row={**p,'prompt_a':preds[a]['prompt'],'prompt_b':preds[b]['prompt'],
                     'florence_box_a':la['feature']['box'].tolist(),
                     'florence_box_b':lb['feature']['box'].tolist(),
                     'all_valid_gt_centers_a':la['gt'][:,1:3].tolist(),
                     'all_valid_gt_centers_b':lb['gt'][:,1:3].tolist(),
                     'selected_gt_center_a':point_a,'selected_gt_center_b':point_b,
                     'point_matches_first_valid_gt':bool(first_match),
                     'box_hit_a':box_hit(la['feature']['box'],point_a,ta),
                     'box_hit_b':box_hit(lb['feature']['box'],point_b,tb),
                     'raw_margin_a':raw_a,'raw_margin_b':raw_b,
                     'fused_margin_a':fused_a,'fused_margin_b':fused_b,
                     'raw_both_rank':raw_a>0 and raw_b>0,
                     'fused_both_rank':fused_a>0 and fused_b>0,
                     'geometry_oracle_iou_a':geo_a,'geometry_oracle_iou_b':geo_b,
                     'geometry_full_success_a':full_a,'geometry_full_success_b':full_b,
                     'pred_a':preds[a]['prediction'],'pred_b':preds[b]['prediction'],
                     'success_a':sa,'success_b':sb,'pair_success':sa and sb,
                     'pred_centers_within_10px':math.dist(preds[a]['prediction'][:2],preds[b]['prediction'][:2])<10,
                     'outcome':f'{int(sa)}{int(sb)}'}
                row['both_box_hit']=row['box_hit_a'] and row['box_hit_b']
                row['both_geometry_iou25']=geo_a>.25 and geo_b>.25
                row['both_geometry_full_success']=full_a and full_b
                if scene_num<args.map_scenes and pair_num==0:
                    target=map_dir/f'{scene_num:03d}_{scene[:12]}.pt'
                    torch.save({'scene_id':scene,'pair':p,
                        'a':{name:aa[name].half() for name in ('raw_part_logits','part_prob','grasp_quality','target_score')},
                        'b':{name:bb[name].half() for name in ('raw_part_logits','part_prob','grasp_quality','target_score')},
                        'gt_a':la['gt'],'gt_b':lb['gt'],'box_a':la['feature']['box'],
                        'box_b':lb['feature']['box'],'transform_a':ta,'transform_b':tb},target)
                    row['maps_path']=str(target)
                records.append(row)
    with (out/'pair_diagnostics.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    result=summarize(records)
    (out/'raw_vs_fused_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/pair_v3_validation_manifest.jsonl')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--pairs',default='runs/pair_v3_validation_pairs.jsonl')
    p.add_argument('--predictions',default='docs/logs/pair_v4/baseline_predictions.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--output',default='docs/logs/pair_v4')
    p.add_argument('--map-scenes',type=int,default=30)
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
