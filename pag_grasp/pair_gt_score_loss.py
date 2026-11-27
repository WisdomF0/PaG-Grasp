"""Pair supervision at any valid grasp center on the actual fused score map."""

import torch
from torch.nn import functional as F


def _center_scores(log_score, grasps, source_hw):
    """Gather distinct, evaluator-aligned GT center cells from [1,1,H,W]."""
    if grasps.ndim != 2 or grasps.shape[1] != 6:
        raise ValueError('grasps must have shape [N,6]')
    height, width = log_score.shape[-2:]
    source_height, source_width = source_hw
    gt = grasps.to(device=log_score.device)
    if not len(gt):
        return None
    x = (gt[:, 1] * width / source_width).long().clamp(0, width - 1)
    y = (gt[:, 2] * height / source_height).long().clamp(0, height - 1)
    cells = (y * width + x).unique()
    return log_score.reshape(-1)[cells]


def bidirectional_gt_score_loss(score_a, score_b, grasps_a, grasps_b,
                                source_hw=(448, 448), margin=0.2):
    """Rank maxima at *all* valid GT centers using the actual top-1 score.

    A/B are distinct prompts on the same image. Geometry is shared and frozen.
    Every valid GT center is eligible; no first-GT or part-mask assumption is made.
    The four comparisons match review_v3's bidirectional structure, replacing
    broad raw-mask averages with fused-score maxima at graspable labeled cells.
    """
    if score_a.shape != score_b.shape or score_a.ndim != 4 or score_a.shape[:2] != (1, 1):
        raise ValueError('Expected matching single-prompt [1,1,H,W] scores')
    if not 0 < margin < 10:
        raise ValueError('margin must be positive and finite')
    if not torch.isfinite(score_a).all() or not torch.isfinite(score_b).all():
        raise ValueError('Score map contains nonfinite values')
    zero = (score_a.sum() + score_b.sum()) * 0
    if not len(grasps_a) or not len(grasps_b):
        return zero, {'valid': 0, 'gt_cells_a': 0, 'gt_cells_b': 0}
    log_a = score_a.clamp_min(1e-12).log()
    log_b = score_b.clamp_min(1e-12).log()
    aa = _center_scores(log_a, grasps_a, source_hw)
    ab = _center_scores(log_a, grasps_b, source_hw)
    ba = _center_scores(log_b, grasps_a, source_hw)
    bb = _center_scores(log_b, grasps_b, source_hw)
    # A maximization across valid centers matches any-valid-GT and top-1.
    raa, rab, rba, rbb = (x.max() for x in (aa, ab, ba, bb))
    loss = torch.stack((F.softplus(margin - raa + rab),
                        F.softplus(margin - rbb + rba),
                        F.softplus(margin - raa + rba),
                        F.softplus(margin - rbb + rab))).mean()
    return loss, {'valid': 1, 'gt_cells_a': len(aa), 'gt_cells_b': len(bb),
                  'responses': [float(x.detach()) for x in (raa, rab, rba, rbb)]}
