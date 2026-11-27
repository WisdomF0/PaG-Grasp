import torch

from pag_grasp.pair_gt_score_loss import bidirectional_gt_score_loss


def grasp(x, y):
    return torch.tensor([[1., x, y, 25., 10., 0.]])


def test_gt_score_pair_direction_symmetry_and_gradient():
    a = torch.full((1, 1, 8, 8), .2, requires_grad=True)
    b = torch.full((1, 1, 8, 8), .2, requires_grad=True)
    ga, gb = grasp(1.5, 1.5), grasp(6.5, 6.5)
    initial, info = bidirectional_gt_score_loss(a, b, ga, gb, source_hw=(8, 8))
    assert info['valid'] == 1
    correct_a, correct_b = a.detach().clone(), b.detach().clone()
    correct_a[0, 0, 1, 1] = .8
    correct_b[0, 0, 6, 6] = .8
    better, _ = bidirectional_gt_score_loss(correct_a, correct_b, ga, gb, source_hw=(8, 8))
    wrong = correct_a.clone()
    wrong[0, 0, 6, 6] = .9
    worse, _ = bidirectional_gt_score_loss(wrong, correct_b, ga, gb, source_hw=(8, 8))
    swapped, _ = bidirectional_gt_score_loss(correct_b, correct_a, gb, ga, source_hw=(8, 8))
    assert better < initial and worse > better
    assert torch.allclose(better, swapped)
    initial.backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert torch.isfinite(b.grad).all() and b.grad.abs().sum() > 0


def test_any_valid_gt_and_missing_gt():
    ga = torch.cat((grasp(1.5, 1.5), grasp(2.5, 2.5)))
    gb = grasp(6.5, 6.5)
    a = torch.full((1, 1, 8, 8), .2, requires_grad=True)
    b = torch.full((1, 1, 8, 8), .2, requires_grad=True)
    with torch.no_grad():
        a[0, 0, 2, 2] = .9
    loss, info = bidirectional_gt_score_loss(a, b, ga, gb, source_hw=(8, 8))
    assert info['gt_cells_a'] == 2 and info['valid'] == 1
    loss.backward()
    assert a.grad[0, 0, 2, 2] != 0
    assert a.grad[0, 0, 1, 1] == 0
    empty = torch.empty(0, 6)
    skipped, info = bidirectional_gt_score_loss(a, b, empty, gb, source_hw=(8, 8))
    assert skipped.item() == 0 and info['valid'] == 0
