"""Check that cached Florence conditions and raw maps truly follow each prompt."""
import argparse
import json
from pathlib import Path

import torch
from pag_grasp.model import PaGGraspHeads


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    selected=[];scenes=set()
    for p in pairs:
        if p['scene_id'] not in scenes:selected.append(p);scenes.add(p['scene_id'])
        if len(selected)>=args.count:break
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device).eval();model.load_state_dict(ck['model'])
    cache=Path(args.features);rows=[]
    with torch.inference_mode():
        for p in selected:
            a=torch.load(cache/(p['a']+'.pt'),map_location='cpu',weights_only=True)
            b=torch.load(cache/(p['b']+'.pt'),map_location='cpu',weights_only=True)
            patch=torch.load(cache/(p['scene_id']+'.dino.pt'),map_location='cpu',weights_only=True).float()[None].to(args.device)
            z=torch.stack((a['z'].float(),b['z'].float())).to(args.device)
            boxes=torch.stack((a['box'].float(),b['box'].float())).to(args.device)
            x=patch.expand(2,-1,-1,-1)
            original=model(x,z,boxes)
            swapped=model(x,z.flip(0),boxes.flip(0))
            raw=original['raw_part_logits'];raw_swapped=swapped['raw_part_logits']
            rows.append({'scene_id':p['scene_id'],'a':p['a'],'b':p['b'],
                         'cache_keys_distinct':p['a']!=p['b'],
                         'same_canvas_transform':a['transform']==b['transform'],
                         'z_l2':float(torch.linalg.vector_norm(z[0]-z[1])),
                         'raw_l2':float(torch.linalg.vector_norm(raw[0]-raw[1])),
                         'swapped_raw_max_error':float((raw.flip(0)-raw_swapped).abs().max()),
                         'swapped_score_max_error':float((original['target_score'].flip(0)-
                                                           swapped['target_score']).abs().max())})
    result={'pairs':len(rows),'scenes':len(scenes),
            'distinct_cache_keys':all(r['cache_keys_distinct'] for r in rows),
            'same_canvas_transform':all(r['same_canvas_transform'] for r in rows),
            'all_z_different':all(r['z_l2']>0 for r in rows),
            'all_raw_maps_different':all(r['raw_l2']>0 for r in rows),
            'max_swap_error':max(r['swapped_raw_max_error'] for r in rows),
            'rows':rows}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',default='runs/pair_v3_validation_pairs.jsonl')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--output',default='docs/logs/pair_v4/prompt_condition_audit.json')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
