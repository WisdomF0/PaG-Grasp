"""Evaluate each Dense training epoch on development validation only."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def run(args):
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for model_name,folder in args.model:
        checkpoints=sorted(Path(folder).glob('epoch_*.pt'))
        if not checkpoints:raise FileNotFoundError(f'No epoch checkpoints in {folder}')
        for checkpoint in checkpoints:
            prediction_path=Path(folder)/(checkpoint.stem+'.val.jsonl')
            if not prediction_path.exists():
                command=[sys.executable,'-m','pag_grasp.evaluate','--manifest',args.manifest,
                         '--features',args.features,'--checkpoint',str(checkpoint),'--split','val',
                         '--valid-rectangles','--output',str(prediction_path),'--device',args.device]
                subprocess.run(command,check=True,capture_output=True,text=True)
            predictions={r['key']:r for r in map(json.loads,prediction_path.read_text().splitlines())}
            paired=[predictions[p['a']]['success_25'] and predictions[p['b']]['success_25']
                    for p in pairs if p['a'] in predictions and p['b'] in predictions]
            rows.append({'model':model_name,'epoch':int(checkpoint.stem.split('_')[-1]),
                         'checkpoint':str(checkpoint),'prompts':len(predictions),
                         'success_25':sum(r['success_25'] for r in predictions.values())/len(predictions),
                         'success_50':sum(r['success_50'] for r in predictions.values())/len(predictions),
                         'mean_iou':sum(r['max_iou'] for r in predictions.values())/len(predictions),
                         'pairs':len(paired),'pair_success_25':sum(paired)/len(paired)})
            print(json.dumps(rows[-1]),flush=True)
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    selected=[]
    for name in dict(args.model):
        group=[r for r in rows if r['model']==name]
        selected.append(max(group,key=lambda r:(r['success_25'],r['pair_success_25'],-r['epoch'])))
    Path(args.selected).write_text(json.dumps(selected,indent=2)+'\n')
    print('selected_on_validation',json.dumps(selected,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',nargs=2,action='append',metavar=('NAME','DIR'),required=True)
    p.add_argument('--manifest',default='runs/manifest_1000.jsonl');p.add_argument('--features',default='runs/features_1000')
    p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',default='reports/dense_long_validation.csv')
    p.add_argument('--selected',default='reports/dense_long_selected.json')
    run(p.parse_args())
