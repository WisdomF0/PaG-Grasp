"""Single bidirectional pre-ROI region objective for verified same-image pairs."""
import torch
from torch.nn import functional as F


def bidirectional_region_loss(raw_a,raw_b,mask_a,mask_b,margin=.2,
                              max_mask_iou=.1,valid_grasps_a=True,valid_grasps_b=True):
    """Four matrix comparisons in review_v3 §5.2, with overlap ignored.

    Inputs are [B,1,H,W] raw logits and aligned binary masks. Invalid samples
    receive zero loss and an explicit validity flag; no predicted region is GT.
    """
    if raw_a.shape!=raw_b.shape or raw_a.ndim!=4 or raw_a.shape[1]!=1:
        raise ValueError('Expected matching [B,1,H,W] raw logits')
    shape=raw_a.shape[-2:]
    def resize(mask):
        if mask.ndim==3:mask=mask[:,None]
        if mask.ndim!=4 or mask.shape[0]!=raw_a.shape[0] or mask.shape[1]!=1:
            raise ValueError('Expected [B,1,H,W] masks')
        return F.interpolate(mask.float().to(raw_a.device),size=shape,mode='nearest')>.5
    ma,mb=resize(mask_a),resize(mask_b)
    overlap=(ma&mb).flatten(1).sum(1)
    union=(ma|mb).flatten(1).sum(1)
    iou=overlap/union.clamp_min(1)
    ea=ma&~mb;eb=mb&~ma
    valid=(union>0)&(iou<max_mask_iou)&(ea.flatten(1).sum(1)>0)&(eb.flatten(1).sum(1)>0)
    va=torch.as_tensor(valid_grasps_a,device=raw_a.device,dtype=torch.bool).expand_as(valid)
    vb=torch.as_tensor(valid_grasps_b,device=raw_a.device,dtype=torch.bool).expand_as(valid)
    valid=valid&va&vb
    if not valid.any():
        return (raw_a.sum()+raw_b.sum())*0,{'valid':0,'batch':raw_a.shape[0],
                                           'mask_iou':iou.detach().cpu().tolist()}
    ea=ea.float();eb=eb.float()
    def mean(logits,mask):
        return (logits*mask).flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1)
    raa,rab=mean(raw_a,ea),mean(raw_a,eb)
    rba,rbb=mean(raw_b,ea),mean(raw_b,eb)
    terms=[F.softplus(margin-raa+rab),F.softplus(margin-rbb+rba),
           F.softplus(margin-raa+rba),F.softplus(margin-rbb+rab)]
    loss=torch.stack(terms).mean(0)[valid].mean()
    return loss,{'valid':int(valid.sum()),'batch':raw_a.shape[0],
                 'mask_iou':iou.detach().cpu().tolist(),
                 'responses':torch.stack((raa,rab,rba,rbb),dim=1)[valid].detach().cpu().tolist()}
