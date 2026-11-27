"""Scene-balanced, semantic-only continuation with one optional pair objective."""
import argparse
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
from pag_grasp.data import GraspDataset,GraspLabelDataset
from pag_grasp.loss import sample_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.pair_region_loss import bidirectional_region_loss
from pag_grasp.pair_gt_score_loss import bidirectional_gt_score_loss
from pag_grasp.train import prepare


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    rng=random.Random(args.seed);torch.manual_seed(args.seed)
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True,exist_ok=True)
    labels=GraspLabelDataset(args.root,args.manifest,'train')
    masks=GraspDataset(args.root,args.manifest,'train')
    if [r['key'] for r in labels.rows]!=[r['key'] for r in masks.rows]:
        raise ValueError('Label and mask dataset indices differ')
    index={r['key']:i for i,r in enumerate(labels.rows)}
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    groups=defaultdict(list)
    for pair in pairs:
        if (pair['a'] not in index or pair['b'] not in index or
            pair['scene_id']!=labels.rows[index[pair['a']]]['scene_id'] or
            pair['scene_id']!=labels.rows[index[pair['b']]]['scene_id'] or
            pair['mask_iou']>=.1 or pair['max_gt_iou']>=.1 or pair['min_center_distance']<28):
            raise ValueError('Invalid train pair')
        groups[pair['scene_id']].append(pair)
    if not groups:raise ValueError('No train pairs')
    scenes=sorted(groups)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=PaGGraspHeads(ck['z_dim']).to(args.device)
    model.load_state_dict(ck['model'])
    for name,param in model.named_parameters():param.requires_grad_(name.startswith('part.'))
    model.adapter.eval();model.geometry.eval();model.part.train()
    optim=torch.optim.AdamW(model.part.parameters(),lr=args.lr,weight_decay=.01)
    config={**vars(args),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'train_manifest_sha256':sha256(args.manifest),'pair_file_sha256':sha256(args.pairs),
            'source_checkpoint_sha256':sha256(args.checkpoint),
            'trainable_modules':['part.film','part.net'],
            'frozen_modules':['Florence-2','DINOv2','adapter','geometry'],
            'train_prompts':len(labels),'pair_scenes':len(scenes),'valid_pairs':len(pairs),
            'depth_weight':0.,'mask_weight':0.,'batch_size':2}
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    def save(step,path):
        torch.save({'model':model.state_dict(),'z_dim':ck['z_dim'],'step':step},out/path)
    save(0,'initial.pt')
    cache=Path(args.features)
    total_pair_steps=0;valid_pair_steps=0;skipped_pair_steps=0;random_steps=0
    with (out/'train.jsonl').open('w') as log:
        for step in range(1,args.steps+1):
            is_pair=rng.random()<args.pair_ratio
            if is_pair:
                scene=scenes[rng.randrange(len(scenes))]
                pair=groups[scene][rng.randrange(len(groups[scene]))]
                samples=[masks[index[pair[k]]] for k in ('a','b')]
                total_pair_steps+=1
                if samples[0]['scene_id']!=samples[1]['scene_id']:
                    raise AssertionError('Pair image mismatch')
            else:
                ia,ib=rng.sample(range(len(labels)),2)
                samples=[labels[ia],labels[ib]];random_steps+=1
            examples=[prepare(s,cache) for s in samples]
            patch=torch.stack([e[0] for e in examples]).to(args.device)
            z=torch.stack([e[1] for e in examples]).to(args.device)
            box=torch.stack([e[2] for e in examples]).to(args.device)
            pred=model(patch,z,box)
            grasp=torch.stack([sample_loss({k:v[j:j+1] for k,v in pred.items()},examples[j][4],
                                           examples[j][3],(448,448),weights=(0.,2.))[0]
                               for j in range(2)]).mean()
            pair_loss=grasp*0
            if is_pair:
                if args.pair_objective=='gt_fused_score':
                    pair_loss,info=bidirectional_gt_score_loss(
                        pred['target_score'][0:1],pred['target_score'][1:2],
                        examples[0][3],examples[1][3],margin=args.margin)
                else:
                    pair_loss,info=bidirectional_region_loss(pred['raw_part_logits'][0:1],
                        pred['raw_part_logits'][1:2],examples[0][4][None,None],examples[1][4][None,None],
                        margin=args.margin,valid_grasps_a=len(examples[0][3])>0,
                        valid_grasps_b=len(examples[1][3])>0)
                if info['valid']:valid_pair_steps+=1
                else:skipped_pair_steps+=1
            loss=grasp+args.pair_weight*pair_loss
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.part.parameters(),1.)
            optim.step()
            if step%args.log_every==0 or step==1:
                record={'step':step,'loss':float(loss.detach()),'grasp_loss':float(grasp.detach()),
                        'pair_loss':float(pair_loss.detach()),'pair_steps':total_pair_steps,
                        'valid_pair_steps':valid_pair_steps,'skipped_pair_steps':skipped_pair_steps,
                        'ordinary_steps':random_steps}
                log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
            if step%args.save_every==0 or step==args.steps:
                save(step,f'step_{step:05d}.pt');save(step,'last.pt')
    print(json.dumps({'steps':args.steps,'pair_steps':total_pair_steps,
                      'valid_pair_steps':valid_pair_steps,'skipped_pair_steps':skipped_pair_steps,
                      'ordinary_steps':random_steps}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--pairs',default='runs/pairs_train_strict_1000.jsonl')
    p.add_argument('--checkpoint',default='reports/backups/o0_best_original.pt')
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=4400)
    p.add_argument('--save-every',type=int,default=1100)
    p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pair-ratio',type=float,default=.25)
    p.add_argument('--pair-weight',type=float,default=0.)
    p.add_argument('--pair-objective',choices=('mask_raw','gt_fused_score'),default='mask_raw')
    p.add_argument('--margin',type=float,default=.2)
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
