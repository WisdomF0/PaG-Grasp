"""Feature-backed Grasp-Anything++ data, no GT mask in the training path."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class FeatureDataset(Dataset):
    def __init__(self,root,manifest,features,split,depth=None):
        self.root=Path(root);self.features=Path(features)
        self.depth=Path(depth) if depth else None
        self.rows=[r for r in map(json.loads,Path(manifest).read_text().splitlines()) if r['split']==split]

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index];key=row['key'];scene=row['scene_id']
        f=torch.load(self.features/(key+'.pt'),map_location='cpu',weights_only=True)
        patch=torch.load(self.features/(scene+'.dino.pt'),map_location='cpu',weights_only=True).float()
        gt=torch.load(self.root/'grasp-anything-pp/grasp_label_positive'/(key+'.pt'),map_location='cpu',weights_only=True).float().reshape(-1,6)
        valid=torch.isfinite(gt).all(1)&(gt[:,3]>=20)&(gt[:,4]>=5)&(gt[:,1]>=0)&(gt[:,1]<416)&(gt[:,2]>=0)&(gt[:,2]<416)
        gt=gt[valid].clone()
        scale,left,top=f['transform']
        gt[:,1:3]=gt[:,1:3]*scale+torch.tensor([left,top])
        gt[:,3:5]*=scale
        sample={'key':key,'scene_id':scene,'prompt':row['prompt'],'patch':patch,'z':f['z'].float(),
                'box':f['box'].float(),'gt':gt,'transform':f['transform']}
        if self.depth:
            sample['depth']=torch.load(self.depth/(scene+'.depth.pt'),map_location='cpu',weights_only=True)['depth'].float()[None]
        return sample


def collate(samples):
    batch={k:torch.stack([s[k] for s in samples]) for k in ('patch','z','box')}
    batch['gt']=[s['gt'] for s in samples]
    if 'depth' in samples[0]:batch['depth']=torch.stack([s['depth'] for s in samples])
    return batch
