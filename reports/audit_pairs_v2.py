"""Audit fixed same-image pairs from saved per-prompt evaluator predictions."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def run(args):
    pairs = [json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    output = {}
    for name, path in args.prediction:
        rows = {r['key']:r for r in map(json.loads, Path(path).read_text().splitlines())}
        eligible = [p for p in pairs if p['a'] in rows and p['b'] in rows]
        a = [rows[p['a']] for p in eligible]
        b = [rows[p['b']] for p in eligible]
        n = len(eligible)
        outcomes = Counter(('1' if x['success_25'] else '0')+('1' if y['success_25'] else '0')
                           for x,y in zip(a,b))
        pa = sum(x['success_25'] for x in a)/n
        pb = sum(x['success_25'] for x in b)/n
        pab = outcomes['11']/n
        output[name] = {
            'prompts':len(rows), 'scenes':len({r['scene_id'] for r in rows.values()}),
            'full_success_25':sum(r['success_25'] for r in rows.values())/len(rows),
            'pairs':n, 'pair_scenes':len({p['scene_id'] for p in eligible}),
            'pair_outcomes':dict(outcomes), 'pair_p_a':pa,'pair_p_b':pb,'pair_p_ab':pab,
            'pair_independence_reference':pa*pb,'pair_delta_independence':pab-pa*pb,
            'pair_prediction_centers_within_10px':sum(math.dist(x['prediction'][:2],y['prediction'][:2])<10
                                                       for x,y in zip(a,b))/n,
            'pair_mask_iou_median':sorted(p['mask_iou'] for p in eligible)[n//2],
            'pair_mask_iou_max':max(p['mask_iou'] for p in eligible),
            'pair_gt_iou_max':max(p['max_gt_iou'] for p in eligible),
        }
    Path(args.output).write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',required=True)
    p.add_argument('--prediction',nargs=2,action='append',metavar=('NAME','JSONL'),required=True)
    p.add_argument('--output',required=True)
    run(p.parse_args())
