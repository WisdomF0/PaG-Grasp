"""Hungarian multi-grasp matching and training-only relative depth distillation."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def representative_gt(gt,max_count=8):
    """Deterministic quality-first farthest selection in center and double-angle space."""
    if len(gt)<=max_count:return gt
    xy=gt[:,1:3]/448
    angle=torch.deg2rad(gt[:,5])*2
    descriptor=torch.cat([xy,angle.sin()[:,None]*.25,angle.cos()[:,None]*.25],1)
    chosen=[int(gt[:,0].argmax())]
    dist=torch.cdist(descriptor,descriptor[chosen]).squeeze(1)
    dist[chosen]=-1
    while len(chosen)<max_count:
        idx=int(dist.argmax());chosen.append(idx)
        dist=torch.minimum(dist,torch.cdist(descriptor,descriptor[idx:idx+1]).squeeze(1))
        dist[chosen]=-1
    return gt[chosen]


def gt_tensors(gt,device):
    g=representative_gt(gt).to(device)
    center=g[:,1:3]/448
    logwh=(g[:,3:5]/448).clamp_min(1e-5).log()
    theta=torch.deg2rad(g[:,5])*2
    sc=torch.stack([theta.sin(),theta.cos()],-1)
    return center,logwh,sc


def layer_loss(layer,gt,negative_weight=.1,center_weight=5.,size_weight=1.,angle_weight=1.,confidence_weight=.5):
    """Per-sample [K] prediction, all GTs, discrete matching outside autograd."""
    p=layer['center'];lw=layer['logwh'];sc=layer['angle_vec'];logits=layer['confidence_logits']
    if len(gt)==0:return p.sum()*0+logits.sum()*0
    target_p,target_lw,target_sc=gt_tensors(gt,p.device)
    center=torch.cdist(p,target_p,p=1)
    size=(lw[:,None]-target_lw[None]).abs().sum(-1)
    angular=1-(sc[:,None]*target_sc[None]).sum(-1)
    cost=center_weight*center+size_weight*size+angle_weight*angular
    rows,cols=linear_sum_assignment(cost.detach().float().cpu().numpy())
    rows=torch.as_tensor(rows,device=p.device);cols=torch.as_tensor(cols,device=p.device)
    pose=cost[rows,cols].mean()
    positive=F.binary_cross_entropy_with_logits(logits[rows],torch.ones_like(logits[rows]))
    unused=torch.ones(len(logits),device=p.device,dtype=torch.bool);unused[rows]=False
    negative=F.binary_cross_entropy_with_logits(logits[unused],torch.zeros_like(logits[unused])) if unused.any() else positive*0
    return pose+confidence_weight*(positive+negative_weight*negative)


def grasp_loss(outputs,gt_batch,deep_weights=(.5,1.)):
    total=outputs[-1]['center'].sum()*0
    for weight,layer in zip(deep_weights,outputs):
        losses=[]
        for i,gt in enumerate(gt_batch):
            one={k:v[i] for k,v in layer.items() if k in ('center','logwh','angle_vec','confidence_logits')}
            losses.append(layer_loss(one,gt))
        total=total+weight*torch.stack(losses).mean()
    return total


def depth_loss(student,teacher,beta=.1):
    """Teacher is pre-normalized relative depth; student is regressed directly."""
    valid=torch.isfinite(teacher)
    if not valid.any():return student.sum()*0
    t=torch.nan_to_num(teacher)
    pixel=F.smooth_l1_loss(student[valid],t[valid])
    dx_s=student[:,:,:,1:]-student[:,:,:,:-1]
    dx_t=t[:,:,:,1:]-t[:,:,:,:-1]
    dy_s=student[:,:,1:,:]-student[:,:,:-1,:]
    dy_t=t[:,:,1:,:]-t[:,:,:-1,:]
    vx=valid[:,:,:,1:]&valid[:,:,:,:-1]
    vy=valid[:,:,1:,:]&valid[:,:,:-1,:]
    grad=(dx_s[vx]-dx_t[vx]).abs().mean() if vx.any() else pixel*0
    grad=grad+((dy_s[vy]-dy_t[vy]).abs().mean() if vy.any() else pixel*0)
    return pixel+beta*grad
