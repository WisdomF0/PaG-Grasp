import torch

from pag_grasp.sweep_gamma import score_with_gamma
from pag_grasp.sweep_score_smoothing import smooth_score
from pag_grasp.train_pair_v2 import region_rank_loss


def test_gamma_one_preserves_original_score():
    a=torch.rand(1,1,4,4)
    q=torch.rand(1,1,4,4)
    pred={'part_prob':a,'grasp_quality':q,'target_score':a*q}
    assert torch.equal(score_with_gamma(pred,1)['target_score'],pred['target_score'])
    assert torch.equal(smooth_score(pred['target_score'],0),pred['target_score'])


def test_region_rank_prefers_own_target_and_has_finite_gradients():
    a=torch.zeros(1,1,9,9,requires_grad=True)
    b=torch.zeros(1,1,9,9,requires_grad=True)
    pa=torch.tensor([[2.,2.]])
    pb=torch.tensor([[6.,6.]])
    initial,_=region_rank_loss(a,b,pa,pb,kernel=1)
    own_a=a.detach().clone();own_b=b.detach().clone()
    own_a[0,0,2,2]=2;own_b[0,0,6,6]=2
    better,_=region_rank_loss(own_a,own_b,pa,pb,kernel=1)
    wrong,_=region_rank_loss(own_a,own_b,pb,pa,kernel=1)
    assert better<initial<wrong
    initial.backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0
