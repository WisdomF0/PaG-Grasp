"""Compare Florence phrase boxes at the pair miner's first valid GT center."""
import json
from pathlib import Path

import torch


def run():
    pairs=[json.loads(x) for x in Path('runs/pair_v3_validation_pairs.jsonl').read_text().splitlines()]
    parsed={x['key']:x for x in map(json.loads,Path('runs/pair_v3_florence_boxes.jsonl').read_text().splitlines())}
    cache=Path('runs/pair_v3_validation_features')
    transforms={}
    counts={'occurrences':0,'first_hit':0,'last_hit':0,'last_label_group_hit':0,'first_or_last_hit':0}
    def hit(box,x,y):return box[0]<=x<=box[2] and box[1]<=y<=box[3]
    for pair in pairs:
        for side in ('a','b'):
            key=pair[side]
            if key not in transforms:
                transforms[key]=torch.load(cache/(key+'.pt'),weights_only=True)['transform']
            scale,left,top=transforms[key]
            x,y=pair['point_'+side]
            x=x*scale+left;y=y*scale+top
            item=parsed[key];boxes=item['boxes'];labels=item['labels']
            group=[box for box,label in zip(boxes,labels)
                   if label.strip().lower()==labels[-1].strip().lower()]
            first=hit(boxes[0],x,y);last=hit(boxes[-1],x,y)
            counts['occurrences']+=1
            counts['first_hit']+=first
            counts['last_hit']+=last
            counts['last_label_group_hit']+=any(hit(box,x,y) for box in group)
            counts['first_or_last_hit']+=first or last
    counts['unique_prompts']=len(transforms)
    counts['rates']={key:counts[key]/counts['occurrences'] for key in
                     ('first_hit','last_hit','last_label_group_hit','first_or_last_hit')}
    Path('reports/box_coverage_v3.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(json.dumps(counts,indent=2))


if __name__=='__main__':run()
