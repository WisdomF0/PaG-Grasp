"""Grasp-Anything++ sample selection and exact modality alignment."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from scripts.zip_reader import ZipMaskReader


def build_manifest(root, output, limit=1000, seed=42):
    root = Path(root)
    ins = root / 'grasp-anything-pp/grasp_instructions'
    images = root / 'grasp-anything/image'
    pos = root / 'grasp-anything-pp/grasp_label_positive'
    rows = []
    # Deterministic sample over directory order; all prompts of selected scenes stay together.
    scene_ids = sorted({p.name[:64] for p in ins.iterdir() if p.suffix == '.pkl'})
    scene_ids.sort(key=lambda s: hashlib.sha256(f'{seed}:{s}'.encode()).digest())
    selected = set(scene_ids[:limit])
    for p in ins.iterdir():
        if p.suffix != '.pkl' or p.name[:64] not in selected:
            continue
        key = p.stem
        if not (images / (key[:64] + '.jpg')).exists() or not (pos / (key + '.pt')).exists():
            continue
        with p.open('rb') as f:
            prompt = pickle.load(f)
        split_hash = int(hashlib.sha256(f'{seed}:{key[:64]}'.encode()).hexdigest()[:8], 16) % 10
        rows.append({'key': key, 'scene_id': key[:64], 'prompt': prompt,
                     'split': 'train' if split_hash < 8 else ('val' if split_hash == 8 else 'test')})
    rows.sort(key=lambda r: r['key'])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return rows


class GraspDataset(Dataset):
    def __init__(self, root, manifest, split):
        self.root = Path(root)
        self.rows = [json.loads(x) for x in Path(manifest).read_text().splitlines()
                     if json.loads(x)['split'] == split]
        self.reader = ZipMaskReader(self.root / 'grasp-anything-pp/part_mask.zip')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        key = row['key']
        image = Image.open(self.root / 'grasp-anything/image' / (row['scene_id'] + '.jpg')).convert('RGB')
        with image:
            image = image.copy()
        gt = torch.load(self.root / 'grasp-anything-pp/grasp_label_positive' / (key + '.pt'),
                        map_location='cpu', weights_only=True).float()
        gt = gt.reshape(-1, 6)
        valid = (torch.isfinite(gt).all(1) & (gt[:, 3] >= 20) & (gt[:, 4] >= 5)
                 & (gt[:, 1] >= 0) & (gt[:, 1] < image.width)
                 & (gt[:, 2] >= 0) & (gt[:, 2] < image.height))
        gt = gt[valid]
        mask = self.reader.load_npy(key + '.npy').astype(np.uint8)
        assert mask.shape == (image.height, image.width)
        return {**row, 'image': image, 'mask': mask, 'grasp': gt,
                'original_hw': (image.height, image.width)}


class GraspLabelDataset(Dataset):
    """Evaluation labels with the same filtering as GraspDataset, without ZIP masks."""
    def __init__(self,root,manifest,split):
        self.root=Path(root)
        self.rows=[r for r in map(json.loads,Path(manifest).read_text().splitlines()) if r['split']==split]

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        with Image.open(self.root/'grasp-anything/image'/(row['scene_id']+'.jpg')) as image:
            width,height=image.size
        gt=torch.load(self.root/'grasp-anything-pp/grasp_label_positive'/(row['key']+'.pt'),
                      map_location='cpu',weights_only=True).float().reshape(-1,6)
        valid=(torch.isfinite(gt).all(1)&(gt[:,3]>=20)&(gt[:,4]>=5)
               &(gt[:,1]>=0)&(gt[:,1]<width)&(gt[:,2]>=0)&(gt[:,2]<height))
        return {**row,'grasp':gt[valid],'original_hw':(height,width)}
