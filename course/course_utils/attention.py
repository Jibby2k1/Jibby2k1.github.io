import math
import torch
from torch import nn

def softmax(x,dim=-1):
    # With every key masked, softmax(-inf, ..., -inf) is undefined.
    # Avoid it before evaluation, so both the output and backward pass are zero.
    empty=torch.isneginf(x).all(dim=dim,keepdim=True)
    safe=torch.where(empty,torch.zeros_like(x),x)
    return torch.where(empty,torch.zeros_like(safe),torch.softmax(safe,dim=dim))

def attention(q,k,v,mask=None,bias=None,return_weights=False):
    logits=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
    if bias is not None:logits=logits+bias
    if mask is not None:
        logits=logits.masked_fill(~mask,float('-inf')) if mask.dtype==torch.bool else logits+mask
    w=softmax(logits); out=w@v
    return (out,w) if return_weights else out

def split_heads(x,heads):return x.reshape(*x.shape[:-1],heads,x.shape[-1]//heads).transpose(-2,-3)
def merge_heads(x):return x.transpose(-2,-3).contiguous().flatten(-2)
def causal_mask(n):return torch.ones(n,n,dtype=torch.bool).tril()
def padding_mask(lengths,n=None):
    lengths=torch.as_tensor(lengths);n=int(lengths.max()) if n is None else n
    return (torch.arange(n,device=lengths.device)[None]<lengths[:,None])[:,None,None,:]

class MultiHeadSelfAttention(nn.Module):
    def __init__(self,width,heads):
        super().__init__();self.heads=heads;self.qkv=nn.Linear(width,3*width);self.out=nn.Linear(width,width);self.last_weights=None
    def forward(self,x,mask=None,bias=None,return_weights=False):
        q,k,v=[split_heads(u,self.heads) for u in self.qkv(x).chunk(3,-1)];y,w=attention(q,k,v,mask,bias,True);self.last_weights=w
        y=self.out(merge_heads(y));return (y,w) if return_weights else y

class TransformerBlock(nn.Module):
    def __init__(self,width,heads,ffn_mult=2):
        super().__init__();self.ln1=nn.LayerNorm(width);self.attn=MultiHeadSelfAttention(width,heads);self.ln2=nn.LayerNorm(width);self.ffn=nn.Sequential(nn.Linear(width,width*ffn_mult),nn.GELU(),nn.Linear(width*ffn_mult,width))
    def forward(self,x,mask=None,bias=None):
        x=x+self.attn(self.ln1(x),mask=mask,bias=bias);return x+self.ffn(self.ln2(x))
