"""Use the original evaluator and scene bootstrap for controlled v4 checkpoints."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from reports.paired_bootstrap_v2 import run as bootstrap_run


def metrics(predictions,pairs):
    data={r['key']:r for r in map(json.loads,Path(predictions).read_text().splitlines())}
    eligible=[p for p in pairs if p['a'] in data and p['b'] in data]
    return {'prompts':len(data),'scenes':len({r['scene_id'] for r in data.values()}),
            'single_success_25':sum(r['success_25'] for r in data.values())/len(data),
            'strict_pair_success_25':sum(data[p['a']]['success_25'] and data[p['b']]['success_25']
                                         for p in eligible)/len(eligible),
            'pairs':len(eligible),'pair_scenes':len({p['scene_id'] for p in eligible})}


def run(args):
    if hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()!=args.val_manifest_sha256:
        raise ValueError('Frozen validation manifest changed')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    base=metrics(args.baseline,pairs)
    if base['prompts']!=1635 or base['pairs']!=1430:
        raise ValueError('Frozen v3 validation denominator mismatch')
    rows=[];selected=[]
    for run_id,folder in args.run:
        folder=Path(folder)
        config=json.loads((folder/'config.json').read_text())
        group=[]
        for ckpt in sorted(folder.glob('step_*.pt')):
            pred=folder/(ckpt.stem+'.val.jsonl')
            if not pred.exists():
                command=[sys.executable,'-m','pag_grasp.evaluate','--manifest',args.manifest,
                         '--features',args.features,'--checkpoint',str(ckpt),'--split','val',
                         '--valid-rectangles','--output',str(pred),'--device',args.device]
                subprocess.run(command,check=True,capture_output=True,text=True)
            score=metrics(pred,pairs)
            ci_path=folder/(ckpt.stem+'.scene_ci.json')
            if not ci_path.exists():
                bootstrap_run(argparse.Namespace(pairs=args.pairs,baseline=args.baseline,
                    candidate=str(pred),output=str(ci_path),bootstrap=3000,seed=42))
            ci=json.loads(ci_path.read_text())
            step=int(ckpt.stem.split('_')[-1])
            row={'run_id':run_id,'git_commit':config['git_commit'],
                 'train_manifest_sha256':config['train_manifest_sha256'],
                 'val_manifest_sha256':args.val_manifest_sha256,
                 'seed':config['seed'],'loss_weights':json.dumps({'pair':config['pair_weight'],
                     'pair_objective':config.get('pair_objective','mask_raw'),
                     'mask':0,'depth':0}),
                 'trainable_modules':'part.film;part.net','steps':step,
                 'effective_epochs':step*2/config['train_prompts'],
                 'checkpoint':str(ckpt),'predictions':str(pred),
                 **score,'delta_pair_pp':100*(score['strict_pair_success_25']-base['strict_pair_success_25']),
                 'bootstrap_ci_low_pp':100*ci['pair_ci95'][0],
                 'bootstrap_ci_high_pp':100*ci['pair_ci95'][1],
                 'pass_gate':score['single_success_25']>=base['single_success_25']
                     and score['strict_pair_success_25']>=base['strict_pair_success_25']+.02
                     and ci['pair_ci95'][0]>0,
                 'raw_bidirectional_rank':None,
                 'notes':'Original evaluator; matched fixed strict pair set; scene bootstrap'}
            rows.append(row);group.append(row)
            print(json.dumps({'run':run_id,'step':step,'single':score['single_success_25'],
                              'pair':score['strict_pair_success_25'],'gate':row['pass_gate']}),flush=True)
        best=max(group,key=lambda r:(r['pass_gate'],r['strict_pair_success_25'],
                                     r['single_success_25'],-r['steps']))
        shutil.copy2(best['checkpoint'],folder/'best.pt')
        selected.append(best)
    with (root/'candidates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (root/'selected_validation.json').write_text(json.dumps(selected,indent=2)+'\n')
    print('selected',json.dumps([{'run':r['run_id'],'step':r['steps'],'gate':r['pass_gate']}
                                 for r in selected]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',nargs=2,action='append',required=True)
    p.add_argument('--manifest',default='runs/pair_v3_validation_manifest.jsonl')
    p.add_argument('--features',default='runs/pair_v3_validation_features')
    p.add_argument('--pairs',default='runs/pair_v3_validation_pairs.jsonl')
    p.add_argument('--baseline',default='docs/logs/pair_v4/baseline_predictions.jsonl')
    p.add_argument('--val-manifest-sha256',default='f3593b1da76212e8cbf284bd57b0dc10bae594c13b6c6a17c5a2c9ba95384d70')
    p.add_argument('--output',default='docs/logs/pair_v4')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
