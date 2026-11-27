"""Create a sealed scene-disjoint final test manifest after model selection."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path


def create(root, development_manifest, output, scenes=500, salt='final-2026-11-24', exclude_manifests=(), split='test'):
    if split not in ('val','test'):
        raise ValueError('split must be val or test')
    root=Path(root)
    forbidden={json.loads(x)['scene_id'] for x in Path(development_manifest).read_text().splitlines()}
    for manifest in exclude_manifests:
        forbidden.update(json.loads(x)['scene_id'] for x in Path(manifest).read_text().splitlines())
    folder=root/'grasp-anything-pp/grasp_instructions'
    ids={p.name[:64] for p in folder.iterdir() if p.suffix=='.pkl'}-forbidden
    chosen=set(sorted(ids,key=lambda x:hashlib.sha256((salt+':'+x).encode()).digest())[:scenes])
    rows=[]
    for p in folder.iterdir():
        if p.suffix!='.pkl' or p.name[:64] not in chosen:continue
        key=p.stem
        if not (root/'grasp-anything/image'/(key[:64]+'.jpg')).exists():continue
        if not (root/'grasp-anything-pp/grasp_label_positive'/(key+'.pt')).exists():continue
        with p.open('rb') as f:prompt=pickle.load(f)
        rows.append({'key':key,'scene_id':key[:64],'prompt':prompt,'split':split})
    rows.sort(key=lambda r:r['key'])
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    assert not ({r['scene_id'] for r in rows}&forbidden)
    print('sealed_'+split+'_scenes',len({r['scene_id'] for r in rows}),'prompts',len(rows),'overlap',0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--development-manifest',default='runs/manifest_1000.jsonl')
    p.add_argument('--exclude-manifest',action='append',default=[],help='Additional scene manifests to exclude')
    p.add_argument('--output',default='runs/final_test_manifest.jsonl')
    p.add_argument('--scenes',type=int,default=500);p.add_argument('--salt',default='final-2026-11-24')
    p.add_argument('--split',choices=('val','test'),default='test')
    a=p.parse_args();create(a.root,a.development_manifest,a.output,a.scenes,a.salt,a.exclude_manifest,a.split)
