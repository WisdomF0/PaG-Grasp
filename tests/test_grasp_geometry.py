import math

import torch

from pag_grasp.evaluate import rotated_iou
from pag_grasp.model import decode_top1
from reports.recompute_metrics import evaluate_grasp


def test_dense_validity_uses_theta_not_double_theta():
    score=torch.tensor([[[[.1,.9],[.5,.1]]]])
    sin2=torch.zeros_like(score)
    cos2=torch.ones_like(score)
    cos2[0,0,0,1]=-1.  # theta = pi/2 at the high-score candidate
    wh=torch.ones(1,2,2,2)*.2
    wh[0,0,0,1]=1.2  # tall after rotation; extends beyond top edge
    decoded=decode_top1({'target_score':score,'sin2':sin2,'cos2':cos2,'wh':wh},
                        min_wh=(20,5))
    assert torch.allclose(decoded[0,:2],torch.tensor([112.,336.]))


def test_pi_periodic_angle_and_any_valid_gt():
    prediction=[100.,100.,60.,20.,math.pi/2]
    gt=torch.tensor([[1.,200.,200.,60.,20.,0.],
                     [1.,100.,100.,60.,20.,-90.]])
    iou,success25,success50=evaluate_grasp(prediction,gt)
    assert math.isclose(iou,1.,abs_tol=1e-6)
    assert success25 and success50
    assert math.isclose(rotated_iou(prediction,[100,100,60,20,-math.pi/2]),1.,abs_tol=1e-6)
