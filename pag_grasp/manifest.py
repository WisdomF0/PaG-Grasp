import argparse
from pag_grasp.data import build_manifest
p=argparse.ArgumentParser();p.add_argument('--root',default='/home/fyh/data');p.add_argument('--output',default='runs/manifest.jsonl');p.add_argument('--scenes',type=int,default=1000)
a=p.parse_args();rows=build_manifest(a.root,a.output,a.scenes);print('rows',len(rows));print({s:sum(r['split']==s for r in rows) for s in ('train','val','test')})
