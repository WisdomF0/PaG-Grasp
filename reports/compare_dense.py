"""Summarize Dense checkpoints and scene-cluster bootstrap differences."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    predictions={name:{r['key']:r for r in map(json.loads,Path(path).read_text().splitlines())}
                 for name,path in args.prediction}
    names=list(predictions)
    common=set.intersection(*(set(records) for records in predictions.values()))
    if any(set(records)!=common for records in predictions.values()):
        raise ValueError('Prediction key sets differ')
    rows={}
    for name,data in predictions.items():
        eligible=[p for p in pairs if p['a'] in data and p['b'] in data]
        rows[name]={'prompts':len(data),'scenes':len({r['scene_id'] for r in data.values()}),
                    'success_25':sum(r['success_25'] for r in data.values())/len(data),
                    'success_50':sum(r['success_50'] for r in data.values())/len(data),
                    'mean_iou':sum(r['max_iou'] for r in data.values())/len(data),
                    'pairs':len(eligible),'pair_scenes':len({p['scene_id'] for p in eligible}),
                    'paired_success_25':sum(data[p['a']]['success_25'] and data[p['b']]['success_25']
                                             for p in eligible)/len(eligible)}
    groups=defaultdict(list)
    for key in common:groups[predictions[names[0]][key]['scene_id']].append(key)
    scene_ids=list(groups);rng=np.random.default_rng(args.seed)
    for name in names[1:]:
        deltas=[]
        for _ in range(args.bootstrap):
            sampled=rng.choice(scene_ids,len(scene_ids),replace=True)
            keys=[key for scene in sampled for key in groups[scene]]
            deltas.append(np.mean([int(predictions[name][key]['success_25'])-
                                   int(predictions[names[0]][key]['success_25']) for key in keys]))
        rows[name]['minus_'+names[0]+'_success_25_ci95']=list(map(float,np.quantile(deltas,[.025,.975])))
    text=json.dumps(rows,indent=2)
    Path(args.output).write_text(text+'\n')
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pairs',required=True)
    p.add_argument('--prediction',action='append',nargs=2,metavar=('NAME','JSONL'),required=True)
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',default='reports/dense_depth_final_comparison.json')
    run(p.parse_args())
