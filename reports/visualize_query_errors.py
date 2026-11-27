"""Show high-confidence misses when another legal query candidate succeeds."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from reports.visualize_prompt_pairs import rectangle


def run(args):
    rows=[json.loads(x) for x in Path(args.candidates).read_text().splitlines()]
    cases=[]
    for r in rows:
        chosen=r['original_index']
        success=[i for i,(ok,legal) in enumerate(zip(r['candidate_success'],r['legal'])) if ok and legal]
        if r['candidate_success'][chosen] or not success:continue
        best=max(success,key=lambda i:r['confidence'][i])
        cases.append((r['confidence'][chosen]-r['confidence'][best],r,best))
    cases.sort(key=lambda x:-x[0]);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    distinct=[];seen=set()
    for case in cases:
        scene=case[1]['scene_id']
        if scene not in seen:distinct.append(case);seen.add(scene)
        if len(distinct)>=args.count:break
    for j,(margin,r,best) in enumerate(distinct):
        image=Image.open(Path(args.root)/'grasp-anything/image'/(r['scene_id']+'.jpg')).convert('RGB')
        fig,ax=plt.subplots(figsize=(5.5,5.5));ax.imshow(image)
        rectangle(ax,r['candidates'][r['original_index']],'red',2)
        rectangle(ax,r['candidates'][best],'lime',2)
        ax.set_title(f"{r['prompt']}\nred top1={r['confidence'][r['original_index']]:.2f}; "
                     f"green valid candidate={r['confidence'][best]:.2f}",fontsize=9)
        ax.axis('off');fig.tight_layout();fig.savefig(out/f'{j:02d}_{r["key"][:12]}.png',dpi=140)
        plt.close(fig)
    print('saved',len(distinct),'from',len(cases),'ranking-error prompts')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidates',default='reports/rerank_e1_val.jsonl')
    p.add_argument('--root',default='/home/fyh/data');p.add_argument('--output',default='reports/figures/query_errors')
    p.add_argument('--count',type=int,default=10);run(p.parse_args())
