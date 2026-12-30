import math
import torch
from torch import nn
from e3nn import o3, nn as enn
from .attention import TransformerBlock
class VectorLinear(nn.Module):
    def __init__(self,ni,no):
        super().__init__();self.mul_in=ni;self.mul_out=no;self.weight=nn.Parameter(torch.randn(ni*no))
    def matrix(self):return self.weight.reshape(self.mul_in,self.mul_out)/math.sqrt(self.mul_in)
    def forward(self,x):return x@self.matrix()
class E3VectorLinear(o3.Linear):
    def __init__(self,ni,no):
        super().__init__(f"{ni}x1o",f"{no}x1o");self.mul_in=ni;self.mul_out=no
    def matrix(self):return self.weight.reshape(self.mul_in,self.mul_out)/math.sqrt(self.mul_in)
class NormAct(nn.Module):
    def __init__(self,n):
        super().__init__();self.biases=nn.Parameter(torch.zeros(n));self.eps2=1e-12;self.act=torch.tanh
    def forward(self,v):
        r=v.square().sum(0).clamp_min(self.eps2).sqrt();return v*(self.act(r+self.biases)/r)
class VectorLayer(nn.Module):
    def __init__(self,ni,no,e3=False):
        super().__init__()
        self.lin=E3VectorLinear(ni,no) if e3 else VectorLinear(ni,no)
        self.non_lin=enn.NormActivation(o3.Irreps(f'{no}x1o'),torch.tanh,epsilon=1e-6,bias=True) if e3 else NormAct(no)
        if e3:self.non_lin.eps2=1e-12;self.non_lin.act=torch.tanh
    def forward(self,x):return self.non_lin(self.lin(x))
class MiniA0(nn.Module):
    def __init__(self,width=32,depth=2,_e3=False):
        super().__init__();self.width=width;self.depth=depth;self._e3=_e3
        self.lyr_list1=nn.ModuleList(nn.Linear(3 if i==0 else width,width) for i in range(depth))
        self.lyr_list2=nn.ModuleList(VectorLayer(2 if i==0 else width,width,_e3) for i in range(depth))
        self.final_lin_vec=E3VectorLinear(width,1) if _e3 else VectorLinear(width,1)
    def scalar_branch(self,s):
        for lyr in self.lyr_list1:s=torch.relu(lyr(s))
        return s
    def vector_branch(self,e,x):
        if self._e3:
            v=torch.cat([x,e],-1)
            for lyr in self.lyr_list2:v=lyr(v)
            return v.reshape(*x.shape[:-1],self.width,3)
        v=torch.stack([x,e],-1).reshape(-1,3,2).transpose(0,1)
        for lyr in self.lyr_list2:v=lyr(v)
        return v.transpose(0,1).reshape(*x.shape[:-1],3,self.width).transpose(-1,-2)
    def messages(self,s,e,x):
        v=self.scalar_branch(s)[...,None]*self.vector_branch(e,x)
        if self._e3:return self.final_lin_vec(v.flatten(-2))
        return torch.einsum('...ci,c->...i',v,self.final_lin_vec.matrix()[:,0])
    def forward(self,s,e,x):return self.messages(s,e,x).sum(-2)
class MiniA0E3nn(MiniA0):
    def __init__(self,width=32,depth=2):super().__init__(width,depth,True)
def copy_parameters(source,target):
    with torch.no_grad():
        a=dict(source.named_parameters());b=dict(target.named_parameters())
        if set(a)!=set(b):raise ValueError((set(a)-set(b),set(b)-set(a)))
        for k in a:b[k].copy_(a[k])
    return target
def neighbour_invariants(s,e,x):
    r=x.norm(dim=-1,keepdim=True);h=x/r.clamp_min(1e-15)
    return torch.cat([s,r,(h*e).sum(-1,keepdim=True),e.norm(dim=-1,keepdim=True)],-1),h
def pair_invariants(e,x):
    h=x/x.norm(dim=-1,keepdim=True).clamp_min(1e-15);d=(x.unsqueeze(-2)-x.unsqueeze(-3)).norm(dim=-1)
    return torch.stack([d,e@e.transpose(-1,-2),h@e.transpose(-1,-2),e@h.transpose(-1,-2),h@h.transpose(-1,-2)],-1)
class PairMLP(nn.Module):
    def __init__(self,width=64,depth=3):
        super().__init__(); layers=[];i=6
        for _ in range(depth):layers.extend([nn.Linear(i,width),nn.GELU()]);i=width
        layers.append(nn.Linear(i,2));self.net=nn.Sequential(*layers)
    def messages(self,s,e,x):
        c=self.net(neighbour_invariants(s,e,x)[0]);return c[...,:1]*x+c[...,1:]*e
    def forward(self,s,e,x):return self.messages(s,e,x).sum(-2)
class MiniB(nn.Module):
    def __init__(self,width=32,depth=2,heads=4,pair_bias=True,bias_hidden=16,ffn_mult=2,**kwargs):
        super().__init__();self.depth=depth;self.heads=heads;self.pair_bias=pair_bias
        self.embed=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width));self.blocks=nn.ModuleList(TransformerBlock(width,heads,ffn_mult) for _ in range(depth));self.ln_f=nn.LayerNorm(width);self.head=nn.Linear(width,2)
        self.bias_mlp=nn.Sequential(nn.Linear(5,bias_hidden),nn.GELU(),nn.Linear(bias_hidden,depth*heads)) if pair_bias else None
        with torch.no_grad():self.head.weight.mul_(.1);self.head.bias.zero_()
    def coefficients(self,s,e,x):
        h=self.embed(neighbour_invariants(s,e,x)[0]);B,M=x.shape[:2]
        bias=None if self.bias_mlp is None else self.bias_mlp(pair_invariants(e,x)).permute(0,3,1,2).reshape(B,self.depth,self.heads,M,M)
        for i,blk in enumerate(self.blocks):h=blk(h,bias=None if bias is None else bias[:,i])
        return self.head(self.ln_f(h))
    def messages(self,s,e,x):
        c=self.coefficients(s,e,x);return c[...,:1]*x+c[...,1:]*e
    def forward(self,s,e,x):return self.messages(s,e,x).sum(-2)
    def attention_weights(self):
        """Attention matrices from the most recent forward pass, one per block."""
        weights=[blk.attn.last_weights for blk in self.blocks]
        if any(w is None for w in weights):raise RuntimeError("Run a forward pass before inspecting attention weights")
        return [w.detach() for w in weights]
def param_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)
def augment(s,e,x,y):
    g,r=torch.linalg.qr(torch.randn(len(x),3,3,device=x.device,dtype=x.dtype));g=g*torch.sign(torch.diagonal(r,dim1=-2,dim2=-1)).unsqueeze(-2)
    return s,e@g.transpose(-1,-2),x@g.transpose(-1,-2),torch.einsum('bij,bj->bi',g,y)
