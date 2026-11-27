import torch

from pag_grasp.depth import AuxiliaryDepthHead,depth_loss
from pag_grasp.model import PaGGraspHeads
from pag_grasp.loss import sample_loss


def test_depth_head_is_training_only_and_adapts_dense_feature():
    model=PaGGraspHeads(1024)
    assert not any('depth' in name or 'query' in name for name in model.state_dict())
    feature=torch.randn(1,128,128,128,requires_grad=True)
    head=AuxiliaryDepthHead()
    predicted=head(feature)
    assert predicted.shape==(1,1,64,64)
    loss=depth_loss(predicted,torch.randn_like(predicted))
    loss.backward()
    assert feature.grad is not None and feature.grad.abs().sum()>0
    assert all(p.grad is None for p in model.part.parameters())
    assert all(p.grad is None for p in model.geometry.parameters())


def test_dense_model_initialization_is_unchanged_by_auxiliary_head():
    torch.manual_seed(42);baseline=PaGGraspHeads(1024)
    torch.manual_seed(42);augmented=PaGGraspHeads(1024);AuxiliaryDepthHead()
    assert all(torch.equal(baseline.state_dict()[name],augmented.state_dict()[name])
               for name in baseline.state_dict())


def test_zero_mask_weight_does_not_change_grasp_loss():
    h,w=8,8
    part=torch.full((1,1,h,w),.5,requires_grad=True)
    prediction={'target_score':torch.full((1,1,h,w),.4,requires_grad=True),
                'part_prob':part,'wh':torch.full((1,2,h,w),1.,requires_grad=True),
                'sin2':torch.zeros(1,1,h,w,requires_grad=True),
                'cos2':torch.ones(1,1,h,w,requires_grad=True),
                'grasp_quality':torch.full((1,1,h,w),.5,requires_grad=True)}
    gt=torch.tensor([[1.,224.,224.,80.,20.,0.]])
    a,_=sample_loss(prediction,torch.zeros(448,448),gt,(448,448),weights=(0.,2.))
    b,_=sample_loss(prediction,torch.ones(448,448),gt,(448,448),weights=(0.,2.))
    assert torch.equal(a,b)
