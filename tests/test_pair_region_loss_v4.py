import torch

from pag_grasp.pair_region_loss import bidirectional_region_loss
from pag_grasp.model import PaGGraspHeads


def maps():
    ma=torch.zeros(1,1,8,8);mb=torch.zeros_like(ma)
    ma[:,:,1:3,1:3]=1;mb[:,:,5:7,5:7]=1
    a=torch.zeros_like(ma,requires_grad=True)
    b=torch.zeros_like(ma,requires_grad=True)
    return a,b,ma,mb


def test_correct_regions_lower_loss_and_wrong_prompt_raise_it():
    a,b,ma,mb=maps()
    baseline,_=bidirectional_region_loss(a,b,ma,mb)
    better_a=a.detach().clone();better_b=b.detach().clone()
    better_a[:,:,1:3,1:3]=2;better_b[:,:,5:7,5:7]=2
    better,_=bidirectional_region_loss(better_a,better_b,ma,mb)
    wrong_a=better_a.clone();wrong_a[:,:,5:7,5:7]=3
    wrong,_=bidirectional_region_loss(wrong_a,better_b,ma,mb)
    assert better<baseline and wrong>better
    reversed_loss,_=bidirectional_region_loss(better_b,better_a,mb,ma)
    assert torch.allclose(better,reversed_loss)
    baseline.backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum()>0
    assert torch.isfinite(b.grad).all() and b.grad.abs().sum()>0


def test_invalid_masks_and_missing_grasp_skip_cleanly():
    a,b,ma,mb=maps()
    for first,second,va in ((torch.zeros_like(ma),mb,True),(ma,ma,True),(ma,mb,False)):
        loss,stats=bidirectional_region_loss(a,b,first,second,valid_grasps_a=va)
        assert stats['valid']==0 and torch.isfinite(loss) and loss.item()==0


def test_mask_overlap_is_ignored_for_valid_pair():
    a,b,ma,mb=maps()
    mb[:,:,2,2]=1
    loss,stats=bidirectional_region_loss(a,b,ma,mb)
    assert stats['valid']==0  # one overlapping cell gives IoU 1/8 >= .1


def test_frozen_adapter_geometry_and_active_semantic_gradient():
    torch.manual_seed(3)
    model=PaGGraspHeads(z_dim=16)
    for name,param in model.named_parameters():param.requires_grad_(name.startswith('part.'))
    patches=torch.randn(2,384,32,32)
    z=torch.randn(2,16)
    boxes=torch.tensor([[20.,20.,170.,170.],[250.,250.,400.,400.]])
    out=model(patches,z,boxes)
    ma=torch.zeros(1,1,128,128);mb=torch.zeros_like(ma)
    ma[:,:,20:40,20:40]=1;mb[:,:,80:100,80:100]=1
    loss,stats=bidirectional_region_loss(out['raw_part_logits'][0:1],
        out['raw_part_logits'][1:2],ma,mb)
    assert stats['valid']==1
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
               for p in model.part.parameters())
    assert all(p.grad is None for p in model.adapter.parameters())
    assert all(p.grad is None for p in model.geometry.parameters())
