"""Training-only relative-depth auxiliary for the original dense adapter."""
import torch
from torch import nn
from torch.nn import functional as F


class AuxiliaryDepthHead(nn.Module):
    """[B,128,128,128] adapter feature -> [B,1,64,64] relative depth."""
    def __init__(self,channels=128):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,64,3,padding=1),
                               nn.GroupNorm(8,64),nn.GELU(),nn.Conv2d(64,1,1))

    def forward(self,feature):
        return self.net(F.interpolate(feature,size=(64,64),mode='bilinear',align_corners=False))


def depth_loss(student,teacher,edge_weight=.1):
    """Both maps use the same 64² canvas and teacher's robust relative scale."""
    if student.shape!=teacher.shape:
        raise ValueError(f'depth shape mismatch: {student.shape} vs {teacher.shape}')
    valid=torch.isfinite(teacher)
    if not valid.any():return student.sum()*0
    target=torch.nan_to_num(teacher)
    pixel=F.smooth_l1_loss(student[valid],target[valid])
    dx=student[:,:,:,1:]-student[:,:,:,:-1]
    tx=target[:,:,:,1:]-target[:,:,:,:-1]
    dy=student[:,:,1:,:]-student[:,:,:-1,:]
    ty=target[:,:,1:,:]-target[:,:,:-1,:]
    vx=valid[:,:,:,1:]&valid[:,:,:,:-1]
    vy=valid[:,:,1:,:]&valid[:,:,:-1,:]
    edge=(dx[vx]-tx[vx]).abs().mean() if vx.any() else pixel*0
    edge=edge+((dy[vy]-ty[vy]).abs().mean() if vy.any() else pixel*0)
    return pixel+edge_weight*edge
