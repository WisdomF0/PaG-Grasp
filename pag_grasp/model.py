"""PaG-Grasp minimal trainable HEAD prototype (not a full dataset/train pipeline).

Inputs are precomputed and FROZEN Florence-2 hidden feature z_T and DINOv2-S patch
features. Generated Florence bounding boxes are NONDIFFERENTIABLE inputs. This
module deliberately does not claim to implement/verify the HF model internals.

Run: python prototype/heads.py
"""
from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def soft_roi(box_xyxy: Tensor, input_hw=(448, 448), output_hw=(128, 128), tau=3.):
    """Create an instruction-conditioned soft box prior in the output feature grid.

    `box_xyxy` has pixel coordinates of the image as supplied to Florence.
    Invalid/missing detection may be encoded by a box with negative coordinates;
    such rows use a uniform prior instead of a hard zero.
    """
    b = box_xyxy.float()
    batch = b.shape[0]
    h, w = output_hw
    h0, w0 = input_hw
    ys = (torch.arange(h, device=b.device, dtype=b.dtype) + .5)[None, :, None]
    xs = (torch.arange(w, device=b.device, dtype=b.dtype) + .5)[None, None, :]
    x1, y1, x2, y2 = b.unbind(dim=-1)
    # source-coordinate boxes -> prediction map coordinate system
    x1 = (x1 * w / w0)[:, None, None]
    x2 = (x2 * w / w0)[:, None, None]
    y1 = (y1 * h / h0)[:, None, None]
    y2 = (y2 * h / h0)[:, None, None]
    prior = torch.sigmoid((xs - x1) / tau) * torch.sigmoid((x2 - xs) / tau)
    prior = prior * torch.sigmoid((ys - y1) / tau) * torch.sigmoid((y2 - ys) / tau)
    invalid = (b[:, :2] < 0).any(dim=-1) | (b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])
    if invalid.any():
        prior = torch.where(invalid[:, None, None], torch.ones_like(prior), prior)
    assert prior.shape == (batch, h, w)
    return prior.unsqueeze(1)


class ConvBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.GELU())

    def forward(self, x):
        return self.net(x)


class DenseAdapter(nn.Module):
    def __init__(self, in_dim=384, channels=128):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, channels, 1)
        self.refine = nn.Sequential(ConvBlock(channels), ConvBlock(channels))

    def forward(self, dino_patches):
        # expected [B, 384, 32, 32] from 448px DINOv2-S/14
        x = F.interpolate(self.proj(dino_patches), scale_factor=4, mode='bilinear', align_corners=False)
        return self.refine(x)


class PartHead(nn.Module):
    def __init__(self, z_dim: int, channels=128, alpha=0.5, eps=1e-3):
        super().__init__()
        self.film = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, 2 * channels))
        self.net = nn.Sequential(ConvBlock(channels), nn.Conv2d(channels, 1, 1))
        self.alpha = alpha
        self.eps = eps

    def forward(self, spatial_feat, text_feat, roi_prior):
        gamma, beta = self.film(text_feat).chunk(2, dim=-1)
        modulated = spatial_feat * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        raw_logits = self.net(modulated)  # IMPORTANT: independent of ROI
        fused_logits = raw_logits + self.alpha * (roi_prior + self.eps).log()
        return raw_logits, torch.sigmoid(fused_logits)


class GeometryHead(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.body = ConvBlock(channels)
        self.out = nn.Conv2d(channels, 5, 1)

    def forward(self, spatial_feat):
        o = self.out(self.body(spatial_feat))
        quality = torch.sigmoid(o[:, 0:1])
        sin2, cos2 = o[:, 1:2], o[:, 2:3]
        norm = torch.sqrt(sin2.square() + cos2.square() + 1e-6)
        sin2, cos2 = sin2 / norm, cos2 / norm
        wh = F.softplus(o[:, 3:5])
        return quality, sin2, cos2, wh


class PaGGraspHeads(nn.Module):
    def __init__(self, z_dim: int, channels=128):
        super().__init__()
        self.adapter = DenseAdapter(384, channels)
        self.part = PartHead(z_dim, channels)
        self.geometry = GeometryHead(channels)

    def forward(self, dino_patch_grid: Tensor, vlm_context: Tensor, box_xyxy: Tensor,
                florence_input_hw=(448, 448), return_features=False) -> dict[str, Tensor]:
        feat = self.adapter(dino_patch_grid)
        roi = soft_roi(box_xyxy, input_hw=florence_input_hw,
                       output_hw=feat.shape[-2:])
        raw_logits, part_prob = self.part(feat, vlm_context, roi)
        quality, sin2, cos2, wh = self.geometry(feat)
        score = quality * part_prob
        output = {'raw_part_logits': raw_logits, 'part_prob': part_prob,
                'grasp_quality': quality, 'sin2': sin2, 'cos2': cos2,
                'wh': wh, 'target_score': score, 'roi_prior': roi}
        return (output, feat) if return_features else output


def decode_top1(pred: dict[str, Tensor], original_hw=(448,448), min_wh=None) -> Tensor:
    """Return [B,5] = (x,y,w,h,theta) in original-image pixels and radians."""
    scores = pred['target_score']
    b, _, h, w = scores.shape
    if min_wh is not None:
        min_w, min_h = min_wh
        ww, hh = pred['wh'][:,0:1], pred['wh'][:,1:2]
        # Geometry head stores sin(2*theta), cos(2*theta).  The bounding
        # extents of a rotated rectangle require sin(theta), cos(theta).
        theta_map = .5*torch.atan2(pred['sin2'], pred['cos2'])
        ss, cc = theta_map.sin().abs(), theta_map.cos().abs()
        extent_x = (ww*cc + hh*ss)/2
        extent_y = (ww*ss + hh*cc)/2
        gx = (torch.arange(w,device=scores.device,dtype=ww.dtype)+.5)[None,None,None,:]
        gy = (torch.arange(h,device=scores.device,dtype=ww.dtype)+.5)[None,None,:,None]
        valid = ((ww >= min_w*w/original_hw[1]) & (hh >= min_h*h/original_hw[0])
                 & (gx >= extent_x) & (gx+extent_x <= w)
                 & (gy >= extent_y) & (gy+extent_y <= h))
        any_valid = valid.flatten(1).any(1)
        scores = torch.where(valid | ~any_valid[:,None,None,None],scores,torch.zeros_like(scores))
    flat_idx = scores.flatten(start_dim=1).argmax(-1)
    y = torch.div(flat_idx, w, rounding_mode='floor')
    x = flat_idx.remainder(w)
    idx = flat_idx[:, None]
    def at(t: Tensor) -> Tensor:
        return t.reshape(b, t.shape[1], -1).gather(-1, idx[:, None].expand(b, t.shape[1], 1)).squeeze(-1)
    s, c = at(pred['sin2'])[:,0], at(pred['cos2'])[:,0]
    theta = .5 * torch.atan2(s, c)
    width, height = at(pred['wh']).unbind(-1)
    h0, w0 = original_hw
    return torch.stack(((x.float()+.5)*w0/w, (y.float()+.5)*h0/h,
                        width*w0/w, height*h0/h, theta), dim=-1)


def paired_swap_loss(raw_a: Tensor, raw_b: Tensor,
                     points_a: Tensor, points_b: Tensor, margin=0.2):
    """Rank PRE-PRIOR logits at two different positive centers, grid coords [B,2] (x,y)."""
    assert raw_a.shape == raw_b.shape
    b, _, h, w = raw_a.shape
    a = raw_a[:,0]
    bb = raw_b[:,0]
    xa, ya = points_a[:,0].long(), points_a[:,1].long()
    xb, yb = points_b[:,0].long(), points_b[:,1].long()
    idx = torch.arange(b, device=raw_a.device)
    return (F.softplus(margin - a[idx,ya,xa] + bb[idx,ya,xa]) +
            F.softplus(margin - bb[idx,yb,xb] + a[idx,yb,xb])).mean()


if __name__ == '__main__':
    torch.manual_seed(42)
    # Small batch for smoke test. No Florence/DINO model downloads required.
    B, DZ = 2, 768  # DZ must be replaced with actual Florence encoder hidden size
    model = PaGGraspHeads(z_dim=DZ)
    patches = torch.randn(B,384,32,32)
    embeddings = torch.randn(B,DZ)
    boxes = torch.tensor([[45.,70.,210.,330.], [120.,60.,370.,390.]])
    out = model(patches, embeddings, boxes)
    grasp = decode_top1(out)
    assert grasp.shape == (B,5)
    # The paired loss must act on learned raw logits, with identical image features.
    alt = model(patches, -embeddings, boxes)
    swap = paired_swap_loss(out['raw_part_logits'], alt['raw_part_logits'],
                            torch.tensor([[12,24],[16,33]]),
                            torch.tensor([[49,62],[61,70]]))
    loss = out['target_score'].mean() + out['raw_part_logits'].square().mean() + .2 * swap
    loss.backward()
    assert model.part.net[-1].weight.grad is not None
    print('PASS: score',tuple(out['target_score'].shape),'grasp',tuple(grasp.shape), 'gradients OK')
