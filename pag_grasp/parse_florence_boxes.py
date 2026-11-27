"""Parse every labeled Florence grounding box from cached generation strings."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoProcessor


TASK='<CAPTION_TO_PHRASE_GROUNDING>'


def parse_answer(processor,answer):
    parsed=processor.post_process_generation(answer,task=TASK,image_size=(448,448)).get(TASK,{})
    boxes=parsed.get('bboxes',[])
    labels=parsed.get('labels',[])
    if len(boxes)!=len(labels):raise ValueError('Florence box/label mismatch')
    return boxes,labels


def run(args):
    processor=AutoProcessor.from_pretrained('microsoft/Florence-2-large-ft',
                                             trust_remote_code=True,local_files_only=True)
    rows=[json.loads(x) for x in Path(args.manifest).read_text().splitlines()]
    cache=Path(args.features);out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    distribution={};mismatch=0
    with out.open('w') as handle:
        for row in rows:
            feature=torch.load(cache/(row['key']+'.pt'),map_location='cpu',weights_only=True)
            boxes,labels=parse_answer(processor,feature['answer'])
            if boxes and not torch.allclose(torch.tensor(boxes[0]),feature['box'].float(),atol=1e-4,rtol=0):
                mismatch+=1
            distribution[len(boxes)]=distribution.get(len(boxes),0)+1
            handle.write(json.dumps({'key':row['key'],'scene_id':row['scene_id'],
                                     'prompt':row['prompt'],'boxes':boxes,'labels':labels},ensure_ascii=False)+'\n')
    summary={'prompts':len(rows),'first_box_mismatches':mismatch,
             'box_count_distribution':distribution,'multi_box_prompts':sum(v for k,v in distribution.items() if k>1)}
    Path(args.summary).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default='runs/pair_v3_validation_manifest.jsonl')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--output',default='runs/pair_v3_florence_boxes.jsonl')
    p.add_argument('--summary',default='reports/pair_v3_florence_boxes_summary.json')
    run(p.parse_args())
