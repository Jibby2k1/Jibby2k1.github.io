import torch
def shielding_weights(x,width=1.,tau=.1):
    o=x.unsqueeze(-2)-x.unsqueeze(-3);r2=x.square().sum(-1).clamp_min(1e-30)
    t=(o*x.unsqueeze(-2)).sum(-1)/r2.unsqueeze(-1);d2=(o.square().sum(-1)-t.square()*r2.unsqueeze(-1)).clamp_min(0)
    w=torch.exp(-d2/width**2)*torch.sigmoid(t/tau)*torch.sigmoid((1-t)/tau)
    return w.masked_fill(torch.eye(x.shape[-2],device=x.device,dtype=torch.bool),0)
def local_shielding_factor(x,sigma=.95,width=1.,tau=.1):return (1-sigma*shielding_weights(x,width,tau)).prod(-1)
def shielded_contributions(s,e,x,sigma=.95,width=1.,a=.5,L=1.,**kwargs):
    a=kwargs.pop("radius",a);L=kwargs.pop("screening_length",L)
    r=x.norm(dim=-1,keepdim=True).clamp_min(a);h=x/r;q=s[...,:1]*e;dot=(h*q).sum(-1,keepdim=True)
    g=3*a/(4*r)*(q+h*dot)+a**3/(4*r**3)*(q-3*h*dot)
    if L is not None:g=g*torch.exp(-(r-a)/L)
    return g*local_shielding_factor(x,sigma,width).unsqueeze(-1)
def shielded_target(*a,**kw):return shielded_contributions(*a,**kw).sum(-2)
