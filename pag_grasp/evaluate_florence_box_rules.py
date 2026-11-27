"""Compare deterministic phrase-box choices using cached Florence generations."""
import argparse
import csv
import json
from pathlib import Path

import torch

from pag_grasp.data import GraspLabelDataset
from pag_grasp.model import PaGGraspHeads,decode_top1,soft_roi
from pag_grasp.sweep_gamma import assess,paired_summary


def box_prior(boxes,labels,rule,device):
    if not boxes:return soft_roi(torch.tensor([[-1.,-1.,-1.,-1.]],device=device))
    if rule=='last_box':selected=[boxes[-1]]
    elif rule=='last_label_union':
        label=labels[-1].strip().lower()
        selected=[b for b,l in zip(boxes,labels) if l.strip().lower()==label]
    else:raise ValueError(rule)
    priors=[soft_roi(torch.tensor([b],device=device)) for b in selected]
    return torch.stack(priors).amax(0)


def run(args):
    if args.split!='val':raise ValueError('Box rule selection is validation-only')
    ds=GraspLabelDataset(args.root,args.manifest,args.split)
    parsed={r['key']:r for r in map(json.loads,Path(args.boxes).read_text().splitlines())}
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rules=('first_box','last_box','last_label_union',
           'first_plus_last_box_0.5','first_plus_last_box_1',
           'first_plus_last_label_0.5','first_plus_last_label_1')
    records={r:{} for r in rules}
    with torch.inference_mode():
        for i,sample in enumerate(ds):
            key,scene=sample['key'],sample['scene_id']
            f=torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True)
            patch=torch.load(cache/(scene+'.dino.pt'),map_location='cpu',weights_only=True)
            pred=model(patch.float()[None].to(args.device),f['z'].float()[None].to(args.device),
                       f['box'].float()[None].to(args.device))
            item=parsed[key]
            for rule in rules:
                if rule=='first_box':score=pred['target_score']
                else:
                    if rule.startswith('first_plus_'):
                        tail_rule='last_label_union' if 'last_label' in rule else 'last_box'
                        weight=float(rule.rsplit('_',1)[1])
                        tail=box_prior(item['boxes'],item['labels'],tail_rule,args.device)
                        roi=torch.maximum(pred['roi_prior'],weight*tail)
                    else:
                        roi=box_prior(item['boxes'],item['labels'],rule,args.device)
                    prob=torch.sigmoid(pred['raw_part_logits']+
                                       model.part.alpha*(roi+model.part.eps).log())
                    score=prob*pred['grasp_quality']
                g=decode_top1({**pred,'target_score':score},min_wh=(20,5))[0].cpu()
                scale,left,top=f['transform']
                g[0]=(g[0]-left)/scale;g[1]=(g[1]-top)/scale;g[2:4]/=scale
                grasp=g.tolist();iou,ok25,ok50=assess(grasp,sample['grasp'])
                records[rule][key]={'key':key,'scene_id':scene,'prompt':sample['prompt'],
                    'prediction':grasp,'max_iou':iou,'success_25':ok25,'success_50':ok50}
            if (i+1)%100==0:print('evaluated',i+1,'/',len(ds),flush=True)
    summaries=[];base=records['first_box']
    for rule,data in records.items():
        rescued=sum(not base[k]['success_25'] and data[k]['success_25'] for k in base)
        harmed=sum(base[k]['success_25'] and not data[k]['success_25'] for k in base)
        summary={'rule':rule,'prompts':len(data),'scenes':len({r['scene_id'] for r in data.values()}),
                 'success_25':sum(r['success_25'] for r in data.values())/len(data),
                 'success_50':sum(r['success_50'] for r in data.values())/len(data),
                 'mean_iou':sum(r['max_iou'] for r in data.values())/len(data),
                 'changed_predictions':sum(base[k]['prediction']!=data[k]['prediction'] for k in base),
                 'rescued_prompts':rescued,'harmed_prompts':harmed,**paired_summary(data,pairs)}
        summaries.append(summary)
        with (out/f'{rule}.jsonl').open('w') as f:
            for row in data.values():f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader();writer.writerows(summaries)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/pair_v3_validation_manifest.jsonl')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--boxes',default='runs/pair_v3_florence_boxes.jsonl')
    p.add_argument('--pairs',default='runs/pair_v3_validation_pairs.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--split',default='val')
    p.add_argument('--output',default='runs/pair_v3_box_rules')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
