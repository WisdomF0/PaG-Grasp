import json
from pathlib import Path

import pytest
import torch

from pag_grasp.model import PaGGraspHeads


def test_real_same_image_prompts_change_dense_semantic_map():
    root=Path(__file__).resolve().parents[1]
    cache=root/'runs/features_1000'
    checkpoint=root/'reports/backups/o0_best_original.pt'
    pair_path=root/'runs/pairs_val_strict_1000.jsonl'
    if not (cache.exists() and checkpoint.exists() and pair_path.exists()):
        pytest.skip('local feature cache and checkpoint unavailable')
    pair=json.loads(pair_path.read_text().splitlines()[0])
    a=torch.load(cache/(pair['a']+'.pt'),weights_only=True,map_location='cpu')
    b=torch.load(cache/(pair['b']+'.pt'),weights_only=True,map_location='cpu')
    assert not torch.equal(a['z'],b['z'])
    ck=torch.load(checkpoint,weights_only=True,map_location='cpu')
    model=PaGGraspHeads(ck['z_dim']).eval();model.load_state_dict(ck['model'])
    patch=torch.load(cache/(pair['scene_id']+'.dino.pt'),weights_only=True,map_location='cpu').float()[None]
    torch.set_num_threads(4)
    with torch.inference_mode():
        out_a=model(patch,a['z'].float()[None],a['box'].float()[None])
        out_b=model(patch,b['z'].float()[None],b['box'].float()[None])
    assert (out_a['part_prob']-out_b['part_prob']).abs().mean()>1e-6
