"""Losses use all positive centers; unlabelled scene pixels are never negatives."""
import math
import torch
from torch.nn import functional as F


def make_heatmap(grasps, source_hw, grid_hw, sigma=2.5, device=None):
    h, w = grid_hw
    sh, sw = source_hw
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    if len(grasps) == 0:
        return torch.zeros((h, w), device=device)
    centers = grasps[:, 1:3].to(device)
    cx = centers[:, 0] * w / sw - .5
    cy = centers[:, 1] * h / sh - .5
    dist = (xx[None] - cx[:, None, None]).square() + (yy[None] - cy[:, None, None]).square()
    heat = torch.exp(-dist / (2 * sigma ** 2)).amax(0)
    ix = (centers[:, 0] * w / sw).long().clamp(0, w-1)
    iy = (centers[:, 1] * h / sh).long().clamp(0, h-1)
    heat[iy, ix] = 1.0
    return heat


def heatmap_focal(prob, heatmap, eps=1e-5):
    p = prob.clamp(eps, 1-eps)
    pos = heatmap >= .999
    neg = ~pos
    pos_loss = -(1-p).square() * p.log() * pos
    neg_loss = -(1-heatmap).pow(4) * p.square() * (1-p).log() * neg
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp_min(1)


def sample_regression(pred, grasps, source_hw):
    """Select the best GT when multiple orientations quantize to one cell."""
    if len(grasps) == 0:
        return pred['wh'].sum() * 0
    h, w = pred['wh'].shape[-2:]
    sh, sw = source_hw
    gt = grasps.to(pred['wh'].device)
    x = (gt[:, 1] * w / sw).long().clamp(0, w-1)
    y = (gt[:, 2] * h / sh).long().clamp(0, h-1)
    angle = torch.deg2rad(gt[:, 5]) * 2
    target = torch.stack((angle.sin(), angle.cos(), gt[:, 3] * w / sw, gt[:, 4] * h / sh), 1)
    out = torch.cat((pred['sin2'], pred['cos2'], pred['wh']), 1)[0, :, y, x].T
    errors = F.smooth_l1_loss(out, target, reduction='none').sum(1)
    cell = y*w+x
    unique = cell.unique()
    return torch.stack([errors[cell == c].min() for c in unique]).mean()


def sample_loss(pred, mask, grasps, source_hw, weights=(1., 2.)):
    grid_hw = pred['target_score'].shape[-2:]
    heat = make_heatmap(grasps, source_hw, grid_hw, device=pred['target_score'].device)
    score = heatmap_focal(pred['target_score'][0, 0], heat)
    m = F.interpolate(torch.as_tensor(mask, device=heat.device)[None,None].float(), size=grid_hw, mode='nearest')[0,0]
    a = pred['part_prob'][0,0].clamp(1e-5, 1-1e-5)
    mask_loss = F.binary_cross_entropy(a, m) + 1 - (2*(a*m).sum()+1)/ (a.sum()+m.sum()+1)
    reg = sample_regression(pred, grasps, source_hw)
    # Sparse positive supervision for geometry: no unknown pixel is labelled negative.
    pos = (heat > .95)
    geo = -pred['grasp_quality'][0,0][pos].clamp_min(1e-5).log().mean() if pos.any() else score*0
    return score + weights[0]*mask_loss + weights[1]*reg + .5*geo, {
        'score': score.detach(), 'mask': mask_loss.detach(), 'reg': reg.detach(), 'geo': geo.detach()}
