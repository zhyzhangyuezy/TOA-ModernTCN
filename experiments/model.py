"""Window-R2: project-adapted two-block ModernTCN, time-major input."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width, kernel, dilation, dropout):
        super().__init__()
        self.dw = nn.Conv1d(width,width,kernel,padding=(kernel//2)*dilation,
                            groups=width,dilation=dilation)
        self.mix = nn.Sequential(nn.GroupNorm(1,width),nn.Conv1d(width,width,1),
                                 nn.Conv1d(width,width,1),nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.Conv1d(width,2*width,1),nn.GELU(),nn.Dropout(dropout),
                                nn.Conv1d(2*width,width,1),nn.Dropout(dropout))

    def forward(self,x):
        # Temporal depthwise convolution on an eight-point signal.
        d=self.dw.dilation[0]
        k=self.dw.kernel_size[0]
        pad=d*(k//2)
        xp=torch.nn.functional.pad(x,(pad,pad))
        w=self.dw.weight[:,0]
        t=self.dw.bias[None,:,None]
        for j in range(k):
            t=t+xp[:,:,j*d:j*d+x.shape[-1]]*w[None,:,j,None]
        return self.fuse(x,t)

    def fuse(self,x,t):
        def point(conv,u):
            return torch.nn.functional.linear(u,conv.weight[:,:,0],conv.bias)
        y=self.mix[0](t).transpose(1,2)
        y=point(self.mix[2],point(self.mix[1],y))
        z=x.transpose(1,2)+self.mix[3](y)
        y=point(self.ff[0],z)
        y=point(self.ff[3],self.ff[2](self.ff[1](y)))
        return (z+self.ff[4](y)).transpose(1,2)


class ModernTCN(nn.Module):
    def __init__(self,with_capacity=False,width=24,kernels=(5,3),dropout=0.0):
        super().__init__()
        self.embed=nn.Conv1d(8,width,1)
        self.blocks=nn.Sequential(Block(width,kernels[0],1,dropout),Block(width,kernels[1],2,dropout))
        self.head=nn.Linear(width+int(with_capacity),1)
        self.with_capacity=with_capacity

    def forward(self,x,base=None):
        if x.ndim!=3 or x.shape[1:]!=(8,8) or (base is not None)!=self.with_capacity:
            raise ValueError("Expected [batch, time, features] and correct capacity mode")
        h=self.blocks(self.embed(x.transpose(1,2)))[:,:,-1]
        if self.with_capacity:
            h=torch.cat((h,base.reshape(-1,1)),1)
        return self.head(h).flatten()
