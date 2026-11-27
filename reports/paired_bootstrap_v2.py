"""Scene-cluster paired CIs for single-prompt and strict-pair success differences."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    base={r['key']:r for r in map(json.loads,Path(args.baseline).read_text().splitlines())}
    candidate={r['key']:r for r in map(json.loads,Path(args.candidate).read_text().splitlines())}
    if set(base)!=set(candidate):raise ValueError('Prediction key mismatch')
    for k in base:
        if base[k]['scene_id']!=candidate[k]['scene_id']:raise ValueError('Scene mismatch')
    groups=defaultdict(lambda:{'prompts':[],'pairs':[]})
    for key,row in base.items():groups[row['scene_id']]['prompts'].append(key)
    for p in pairs:
        if p['a'] in base and p['b'] in base:groups[p['scene_id']]['pairs'].append(p)
    scenes=list(groups);rng=np.random.default_rng(args.seed)
    single=[];paired=[]
    for _ in range(args.bootstrap):
        draw=rng.choice(scenes,len(scenes),replace=True)
        sd=[];pd=[]
        for scene in draw:
            sd.extend(int(candidate[k]['success_25'])-int(base[k]['success_25'])
                      for k in groups[scene]['prompts'])
            pd.extend(int(candidate[p['a']]['success_25'] and candidate[p['b']]['success_25'])-
                      int(base[p['a']]['success_25'] and base[p['b']]['success_25'])
                      for p in groups[scene]['pairs'])
        single.append(np.mean(sd));paired.append(np.mean(pd))
    result={'prompts':len(base),'pairs':sum(len(x['pairs']) for x in groups.values()),
            'scenes':len(scenes),'pair_scenes':sum(bool(x['pairs']) for x in groups.values()),
            'single_delta':float(np.mean([int(candidate[k]['success_25'])-int(base[k]['success_25']) for k in base])),
            'pair_delta':float(np.mean([int(candidate[p['a']]['success_25'] and candidate[p['b']]['success_25'])-
                                         int(base[p['a']]['success_25'] and base[p['b']]['success_25'])
                                         for p in pairs if p['a'] in base and p['b'] in base])),
            'single_ci95':list(map(float,np.quantile(single,[.025,.975]))),
            'pair_ci95':list(map(float,np.quantile(paired,[.025,.975])))}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',required=True);p.add_argument('--baseline',required=True)
    p.add_argument('--candidate',required=True);p.add_argument('--output',required=True)
    p.add_argument('--bootstrap',type=int,default=3000);p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
