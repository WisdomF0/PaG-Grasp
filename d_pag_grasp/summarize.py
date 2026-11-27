"""Summarize per-prompt and conservative paired results with scene bootstrap."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def summarize(paths,pairs_path,seed=42,repetitions=2000):
    pairs=[json.loads(x) for x in Path(pairs_path).read_text().splitlines()]
    predictions={name:{r['key']:r for r in map(json.loads,Path(path).read_text().splitlines())}
                 for name,path in paths.items()}
    results={}
    for name,rows in predictions.items():
        eligible=[p for p in pairs if p['a'] in rows and p['b'] in rows]
        successes=[rows[p['a']]['success_25'] and rows[p['b']]['success_25'] for p in eligible]
        results[name]={'prompts':len(rows),'scenes':len({r['scene_id'] for r in rows.values()}),
                       'success_25':sum(r['success_25'] for r in rows.values())/len(rows),
                       'success_50':sum(r['success_50'] for r in rows.values())/len(rows),
                       'mean_iou':sum(r['max_iou'] for r in rows.values())/len(rows),
                       'pairs':len(eligible),'pair_scenes':len({p['scene_id'] for p in eligible}),
                       'paired_success_25':sum(successes)/len(successes) if successes else None}
    if len(predictions)>=2:
        names=list(predictions)
        common=set.intersection(*(set(d) for d in predictions.values()))
        scenes=defaultdict(list)
        for key in common:scenes[predictions[names[0]][key]['scene_id']].append(key)
        rng=np.random.default_rng(seed);ids=list(scenes)
        for a,b in zip(names[:-1],names[1:]):
            deltas=[]
            for _ in range(repetitions):
                sample=rng.choice(ids,size=len(ids),replace=True)
                keys=[key for scene in sample for key in scenes[scene]]
                deltas.append(np.mean([predictions[b][k]['success_25']-predictions[a][k]['success_25'] for k in keys]))
            results[f'{b}_minus_{a}_success_25_ci95']=list(map(float,np.quantile(deltas,[.025,.975])))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pairs',required=True)
    p.add_argument('--prediction',action='append',nargs=2,metavar=('NAME','JSONL'),required=True)
    p.add_argument('--output');args=p.parse_args()
    result=summarize(dict(args.prediction),args.pairs)
    text=json.dumps(result,indent=2)
    if args.output:Path(args.output).write_text(text+'\n')
    print(text)
