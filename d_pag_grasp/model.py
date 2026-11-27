"""D-PaG-Grasp: frozen-backbone features -> trainable deformable grasp queries.

Inputs are cached, detached Florence context and DINOv2 patches. Relative depth is
never an input to this module and the inference state dict contains no depth head.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


def conv(c):
    return nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.GELU())


class SharedAdapter(nn.Module):
    """[B,384,32,32] -> [B,C,64,64], shared by grasp and optional depth loss."""
    def __init__(self, channels=128):
        super().__init__()
        self.project=nn.Conv2d(384,channels,1)
        self.refine=nn.Sequential(conv(channels),conv(channels))
    def forward(self,patches):
        x=F.interpolate(self.project(patches),scale_factor=2,mode='bilinear',align_corners=False)
        return x+self.refine(x)


def anchors(boxes,canvas=448):
    """12 ROI + 4 global anchors; invalid boxes use a full 4x4 grid."""
    b=boxes.float();device=b.device
    gx=torch.tensor([.125,.375,.625,.875],device=device)
    gy=torch.tensor([1/6,.5,5/6],device=device)
    yy,xx=torch.meshgrid(gy,gx,indexing='ij')
    fractions=torch.stack([xx.flatten(),yy.flatten()],-1)
    lo=(b[:,:2]/canvas).clamp(0,1);hi=(b[:,2:]/canvas).clamp(0,1)
    roi=lo[:,None,:]+fractions[None]*(hi-lo)[:,None,:]
    quadrant=torch.tensor([[.25,.25],[.75,.25],[.25,.75],[.75,.75]],device=device).expand(len(b),-1,-1)
    out=torch.cat([roi,quadrant],1)
    full_axis=torch.tensor([.125,.375,.625,.875],device=device)
    fy,fx=torch.meshgrid(full_axis,full_axis,indexing='ij')
    full=torch.stack([fx.flatten(),fy.flatten()],-1)[None].expand(len(b),-1,-1)
    valid=(b[:,:2]>=0).all(-1)&(b[:,2]>b[:,0])&(b[:,3]>b[:,1])
    return torch.where(valid[:,None,None],out,full).clamp(1e-4,1-1e-4)


def sample_features(features,points):
    """Bilinear sample features at normalized [B,N,2] points."""
    grid=(points*2-1).unsqueeze(2)
    sampled=F.grid_sample(features,grid,mode='bilinear',padding_mode='border',align_corners=False)
    return sampled.squeeze(-1).transpose(1,2)


class DeformLayer(nn.Module):
    def __init__(self,channels=128,heads=4,points=4,radius=.12,dynamic=True):
        super().__init__()
        assert channels%heads==0
        self.heads,self.points,self.radius,self.dynamic=heads,points,radius,dynamic
        self.value=nn.Conv2d(channels,channels,1)
        self.offset=nn.Linear(channels,heads*points*2)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        self.weights=nn.Linear(channels,heads*points)
        self.output=nn.Linear(channels,channels)
        self.norm1=nn.LayerNorm(channels)
        self.ffn=nn.Sequential(nn.Linear(channels,channels*2),nn.GELU(),nn.Linear(channels*2,channels))
        self.norm2=nn.LayerNorm(channels)
        self.refine=nn.Linear(channels,6)
        nn.init.zeros_(self.refine.weight);nn.init.zeros_(self.refine.bias)
        self.confidence=nn.Linear(channels,1)
        base=torch.tensor([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]])
        self.register_buffer('base_offsets',base[None].expand(heads,-1,-1).clone())

    def forward(self,q,p,logwh,sc,features):
        b,k,c=q.shape;h,m=self.heads,self.points
        delta=torch.tanh(self.offset(q)).view(b,k,h,m,2) if self.dynamic else torch.zeros(b,k,h,m,2,device=q.device,dtype=q.dtype)
        points=(p[:,:,None,None,:]+self.radius*(self.base_offsets[None,None]+delta)).clamp(0,1)
        sampled=sample_features(self.value(features),points.reshape(b,k*h*m,2))
        sampled=sampled.reshape(b,k,h,m,h,c//h)
        head_index=torch.arange(h,device=q.device).view(1,1,h,1,1,1).expand(b,k,h,m,1,c//h)
        sampled=sampled.gather(4,head_index).squeeze(4)
        alpha=self.weights(q).view(b,k,h,m).softmax(-1)
        context=(sampled*alpha[...,None]).sum(3).reshape(b,k,c)
        q=self.norm1(q+self.output(context))
        q=self.norm2(q+self.ffn(q))
        d=self.refine(q)
        p=torch.sigmoid(torch.logit(p.clamp(1e-4,1-1e-4))+d[...,:2])
        logwh=(logwh+d[...,2:4]).clamp(-6.,0.)
        sc=F.normalize(sc+d[...,4:6],dim=-1,eps=1e-6)
        confidence=self.confidence(q).squeeze(-1)
        return q,p,logwh,sc,confidence,points


class DPaGGrasp(nn.Module):
    """16-query, two-layer grasp decoder. Prediction requires no depth tensor."""
    def __init__(self,z_dim=1024,channels=128,dynamic=True,init_wh=(130.88876342773438/416,33.624881744384766/416)):
        super().__init__()
        self.adapter=SharedAdapter(channels)
        self.text=nn.Sequential(nn.LayerNorm(z_dim),nn.Linear(z_dim,channels))
        self.local=nn.Linear(channels,channels)
        self.position=nn.Sequential(nn.Linear(4,channels),nn.GELU(),nn.Linear(channels,channels))
        self.slots=nn.Parameter(torch.randn(16,channels)*.02)
        self.query_norm=nn.LayerNorm(channels)
        self.layers=nn.ModuleList([DeformLayer(channels,radius=.12,dynamic=dynamic),
                                   DeformLayer(channels,radius=.06,dynamic=dynamic)])
        self.register_buffer('initial_logwh',torch.tensor(init_wh).log())
        self.dynamic=dynamic

    def forward(self,patches,z,boxes,return_features=False):
        features=self.adapter(patches)
        p=anchors(boxes).to(features.dtype)
        local=sample_features(features,p)
        pe=torch.cat([p,torch.sin(2*torch.pi*p)],-1)
        q=self.query_norm(self.slots[None]+self.text(z)[:,None]+self.local(local)+self.position(pe))
        logwh=self.initial_logwh[None,None].expand(len(z),16,-1)
        sc=torch.zeros(len(z),16,2,device=z.device,dtype=q.dtype);sc[...,1]=1
        outputs=[]
        for layer in self.layers:
            q,p,logwh,sc,confidence,points=layer(q,p,logwh,sc,features)
            outputs.append({'center':p,'logwh':logwh,'angle_vec':sc,'confidence_logits':confidence,
                            'sample_points':points,'grasps':torch.cat([p,logwh.exp(),.5*torch.atan2(sc[...,0:1],sc[...,1:2])],-1)})
        return (outputs,features) if return_features else outputs


class AuxiliaryDepthHead(nn.Module):
    """Training-only head. Never added to DPaGGrasp or its inference checkpoint."""
    def __init__(self,channels=128):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(self,features):return self.net(features)


def decode_top1(outputs,original_hw=(416,416),transform=(448/416,0,0),min_wh=(20,5)):
    """Select highest-confidence legal candidate; return original [x,y,w,h,theta,score]."""
    final=outputs[-1];g=final['grasps'];score=final['confidence_logits'].sigmoid()
    x,y,w,h,t=g.unbind(-1)
    ex=(w*t.cos().abs()+h*t.sin().abs())/2
    ey=(w*t.sin().abs()+h*t.cos().abs())/2
    valid=(w*448>=min_wh[0])&(h*448>=min_wh[1])&(x>=ex)&(x+ex<=1)&(y>=ey)&(y+ey<=1)
    fallback=~valid.any(1)
    score=score.masked_fill(~valid&~fallback[:,None],-1)
    idx=score.argmax(1);chosen=g[torch.arange(len(g),device=g.device),idx]
    conf=final['confidence_logits'].sigmoid()[torch.arange(len(g),device=g.device),idx]
    scale,left,top=transform
    cx=(chosen[:,0]*448-left)/scale;cy=(chosen[:,1]*448-top)/scale
    wh=chosen[:,2:4]*448/scale
    return torch.cat([cx[:,None],cy[:,None],wh,chosen[:,4:5],conf[:,None]],-1)
