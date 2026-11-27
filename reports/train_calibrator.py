"""Fit one GT-trained linear candidate scorer on train; select on validation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def features(record,index):
    x,y,w,h,_=record['candidates'][index]
    scale,left,top=record['transform']
    x=(x*scale+left)/448;y=(y*scale+top)/448
    w=w*scale/448;h=h*scale/448
    x1,y1,x2,y2=[v/448 for v in record['florence_box']]
    valid_box=x1>=0 and y1>=0 and x2>x1 and y2>y1
    if valid_box:
        bw=max(x2-x1,1e-4);bh=max(y2-y1,1e-4)
        outside=max((x1-x)/bw,0,(x-x2)/bw)+max((y1-y)/bh,0,(y-y2)/bh)
        inside=float(x1<=x<=x2 and y1<=y<=y2)
    else:outside=0.;inside=0.
    confidence=min(max(record['confidence'][index],1e-5),1-1e-5)
    return [math.log(confidence/(1-confidence)),math.log(max(w,1e-5)),
            math.log(max(h,1e-5)),outside,inside,float(index<12)]


def main(args):
    train=[json.loads(x) for x in Path(args.train).read_text().splitlines()]
    val=[json.loads(x) for x in Path(args.val).read_text().splitlines()]
    pairs=[json.loads(x) for x in Path(args.pairs).read_text().splitlines()]
    x=[];y=[];weight=[]
    for r in train:
        legal=[i for i,v in enumerate(r['legal']) if v]
        for i in legal:
            x.append(features(r,i));y.append(int(r['candidate_success'][i]));weight.append(1/len(legal))
    x=np.asarray(x);y=np.asarray(y);weight=np.asarray(weight)
    scaler=StandardScaler().fit(x);model=LogisticRegression(C=1.,max_iter=500,random_state=42)
    model.fit(scaler.transform(x),y,sample_weight=weight)
    predictions={}
    for r in val:
        feature=scaler.transform(np.asarray([features(r,i) for i in range(16)]))
        score=model.decision_function(feature)
        score=np.where(r['legal'],score,-np.inf)
        selected=int(np.argmax(score))
        predictions[r['key']]={'success':r['candidate_success'][selected],'index':selected,
                               'original_success':r['candidate_success'][r['original_index']]}
    main_score=np.mean([r['success'] for r in predictions.values()])
    base_score=np.mean([r['original_success'] for r in predictions.values()])
    eligible=[p for p in pairs if p['a'] in predictions and p['b'] in predictions]
    pair=np.mean([predictions[p['a']]['success'] and predictions[p['b']]['success'] for p in eligible])
    base_pair=np.mean([predictions[p['a']]['original_success'] and predictions[p['b']]['original_success'] for p in eligible])
    result={'train_prompts':len(train),'train_legal_candidates':len(y),'positive_fraction':float(y.mean()),
            'validation_prompts':len(val),'baseline_success_25':float(base_score),
            'calibrated_success_25':float(main_score),'baseline_pair':float(base_pair),
            'calibrated_pair':float(pair),'features':['confidence_logit','log_w','log_h','roi_outside','roi_inside','roi_slot'],
            'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
            'coefficient':model.coef_[0].tolist(),'intercept':float(model.intercept_[0])}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',default='reports/rerank_e1_train.jsonl')
    p.add_argument('--val',default='reports/rerank_e1_val.jsonl')
    p.add_argument('--pairs',default='runs/pairs_val_strict_1000.jsonl')
    p.add_argument('--output',default='reports/calibration_result.json')
    main(p.parse_args())
