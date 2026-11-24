"""Summarize per-prompt predictions and conservative paired success."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--predictions',required=True);p.add_argument('--pairs')
a=p.parse_args()
rows=[json.loads(x) for x in Path(a.predictions).read_text().splitlines()]
n=len(rows)
summary={'prompts':n,'mean_iou':sum(r['max_iou'] for r in rows)/max(n,1),
         'success_25':sum(r['success_25'] for r in rows)/max(n,1),
         'success_50':sum(r['success_50'] for r in rows)/max(n,1)}
if a.pairs:
    pair_rows=[json.loads(x) for x in Path(a.pairs).read_text().splitlines()]
    by_key={r['key']:r for r in rows}
    valid=[p for p in pair_rows if p['a'] in by_key and p['b'] in by_key]
    summary['pairs']=len(valid)
    summary['paired_success_25']=sum(by_key[p['a']]['success_25'] and by_key[p['b']]['success_25'] for p in valid)/max(len(valid),1)
print(json.dumps(summary,indent=2))
