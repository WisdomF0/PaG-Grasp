"""Heuristic failure tags for the 100 displayed validation pairs."""
import csv
import json
from collections import Counter
from pathlib import Path


def run():
    index=json.loads(Path('reports/visualizations_v2/index.json').read_text())
    diag={(r['a'],r['b']):r for r in map(json.loads,Path('reports/prompt_pairs_dense.jsonl').read_text().splitlines())}
    rows=[]
    for item in index:
        d=diag[(item['a'],item['b'])]
        for side in ('a','b'):
            if d[f'pred_success_{side}']:kind='success'
            elif not d[f'{side}_box_hit']:kind='florence_box_miss'
            elif d[f'geometry_oracle_iou_{side}']<=.25:kind='geometry_at_gt'
            elif d[f'score_margin_{side}']<=0:kind='cross_prompt_score_rank'
            else:kind='peak_or_decode'
            rows.append({'scene_id':item['scene_id'],'key':item[side],
                         'visualization':item['path'],'success':d[f'pred_success_{side}'],
                         'box_hit':d[f'{side}_box_hit'],
                         'raw_margin':d[f'raw_margin_{side}'],
                         'score_margin':d[f'score_margin_{side}'],
                         'geometry_oracle_iou':d[f'geometry_oracle_iou_{side}'],
                         'heuristic_category':kind})
    with Path('reports/visual_failures_v2.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts=dict(Counter(x['heuristic_category'] for x in rows))
    Path('reports/visual_failures_v2.json').write_text(json.dumps({'pairs':len(index),
        'scenes':len({x['scene_id'] for x in index}),'prompts':len(rows),'categories':counts},indent=2)+'\n')
    print(counts)


if __name__=='__main__':run()
