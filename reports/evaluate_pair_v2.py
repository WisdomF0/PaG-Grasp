"""Evaluate all semantic-only continuation checkpoints on validation."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    rows=[]
    for name,folder in args.model:
        for checkpoint in sorted(Path(folder).glob('step_*.pt')):
            prediction=Path(folder)/(checkpoint.stem+'.val.jsonl')
            if not prediction.exists():
                subprocess.run([sys.executable,'-m','pag_grasp.evaluate','--manifest',args.manifest,
                                '--features',args.features,'--checkpoint',str(checkpoint),
                                '--split','val','--valid-rectangles','--output',str(prediction),
                                '--device',args.device],check=True,capture_output=True,text=True)
            data={r['key']:r for r in map(json.loads,prediction.read_text().splitlines())}
            eligible=[p for p in pairs if p['a'] in data and p['b'] in data]
            rows.append({'model':name,'step':int(checkpoint.stem.split('_')[1]),
                         'checkpoint':str(checkpoint),'prediction':str(prediction),
                         'prompts':len(data),'success_25':sum(r['success_25'] for r in data.values())/len(data),
                         'success_50':sum(r['success_50'] for r in data.values())/len(data),
                         'pairs':len(eligible),
                         'pair_success_25':sum(data[p['a']]['success_25'] and data[p['b']]['success_25']
                                               for p in eligible)/len(eligible)})
            print(json.dumps(rows[-1]),flush=True)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',required=True)
    p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',default='reports/pair_v2_validation.csv')
    run(p.parse_args())
