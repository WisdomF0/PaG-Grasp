"""Evaluate fixed, training-free Dense score candidates on a disjoint validation set."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from pag_grasp.data import GraspLabelDataset
from pag_grasp.model import PaGGraspHeads,decode_top1
from pag_grasp.sweep_gamma import assess,paired_summary


def candidate_scores(pred,eps=1e-3):
    """Return predeclared score maps; no GT or other prompt enters a policy."""
    a=pred['part_prob'];q=pred['grasp_quality'];raw=pred['raw_part_logits'];roi=pred['roi_prior']
    base=pred['target_score']
    result={'baseline':(base,False)}
    raw_proxy=torch.sigmoid(raw)*q
    inside=roi>=.5
    max_inside=raw_proxy.masked_fill(~inside,-1).amax((1,2,3))
    max_outside=raw_proxy.masked_fill(inside,-1).amax((1,2,3))
    ratio=max_outside/max_inside.clamp_min(1e-6)
    for alpha in (.1,.25):
        alternate=torch.sigmoid(raw+alpha*(roi+eps).log())*q
        for threshold in (1.05,1.2,1.5,2.0):
            use=(max_outside>=0)&(ratio>threshold)
            result[f'fallback_a{alpha:g}_r{threshold:g}']=(torch.where(use[:,None,None,None],alternate,base),bool(use[0]))
    for kernel in (3,5):
        s=F.avg_pool2d(pred['sin2'],kernel,stride=1,padding=kernel//2)
        c=F.avg_pool2d(pred['cos2'],kernel,stride=1,padding=kernel//2)
        coherence=torch.sqrt(s.square()+c.square()+1e-6).clamp(max=1)
        for power in (1.,2.):
            result[f'orient_k{kernel}_p{power:g}']=(base*coherence.pow(power),False)
    for kernel in (5,9):
        pooled_quality=F.avg_pool2d(q,kernel,stride=1,padding=kernel//2)
        result[f'quality_pool_k{kernel}']=(a*pooled_quality,False)
    return result,{'raw_outside_inside_ratio':float(ratio[0]),
                   'raw_inside_max':float(max_inside[0]),'raw_outside_max':float(max_outside[0])}


def run(args):
    if args.split!='val':raise ValueError('Candidate selection is validation-only')
    ds=GraspLabelDataset(args.root,args.manifest,args.split)
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    records={};triggers={};diagnostics=[]
    with torch.inference_mode():
        for i,sample in enumerate(ds):
            key,scene=sample['key'],sample['scene_id']
            f=torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True)
            patch=torch.load(cache/(scene+'.dino.pt'),map_location='cpu',weights_only=True)
            pred=model(patch.float()[None].to(args.device),f['z'].float()[None].to(args.device),
                       f['box'].float()[None].to(args.device))
            scores,diag=candidate_scores(pred,model.part.eps)
            diagnostics.append({'key':key,'scene_id':scene,'prompt':sample['prompt'],
                                'florence_box':f['box'].tolist(),**diag})
            for name,(score,trigger) in scores.items():
                if name=='baseline' and not torch.equal(score,pred['target_score']):
                    raise AssertionError('Baseline score changed')
                g=decode_top1({**pred,'target_score':score},min_wh=(20,5))[0].cpu()
                scale,left,top=f['transform']
                g[0]=(g[0]-left)/scale;g[1]=(g[1]-top)/scale;g[2:4]/=scale
                grasp=g.tolist();iou,ok25,ok50=assess(grasp,sample['grasp'])
                records.setdefault(name,{})[key]={'key':key,'scene_id':scene,'prompt':sample['prompt'],
                    'prediction':grasp,'max_iou':iou,'success_25':ok25,'success_50':ok50}
                triggers[name]=triggers.get(name,0)+int(trigger)
            if (i+1)%100==0:print('evaluated',i+1,'/',len(ds),flush=True)
    summaries=[]
    for name,data in records.items():
        summary={'candidate':name,'prompts':len(data),'scenes':len({r['scene_id'] for r in data.values()}),
                 'success_25':sum(r['success_25'] for r in data.values())/len(data),
                 'success_50':sum(r['success_50'] for r in data.values())/len(data),
                 'mean_iou':sum(r['max_iou'] for r in data.values())/len(data),
                 'fallback_trigger_count':triggers[name],**paired_summary(data,pairs)}
        summaries.append(summary)
        with (out/f'{name}.jsonl').open('w') as f:
            for row in data.values():f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader();writer.writerows(summaries)
    with (out/'fallback_diagnostics.jsonl').open('w') as f:
        for row in diagnostics:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/pair_v3_validation_manifest.jsonl')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--pairs',default='runs/pair_v3_validation_pairs.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--split',default='val')
    p.add_argument('--output',default='runs/pair_v3_candidates')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
