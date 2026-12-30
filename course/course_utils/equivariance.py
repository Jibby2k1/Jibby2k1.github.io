import numpy as np
import torch
def random_o3(n=None,seed=0,proper=False,dtype=torch.float64):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(1 if n is None else n,3,3)))
    q*=np.sign(np.diagonal(r,axis1=-2,axis2=-1))[:,None,:]
    desired=np.ones(len(q)) if proper else np.where(np.arange(len(q))%2==0,1.,-1.)
    if n is None and not proper:desired[0]=np.sign(np.linalg.det(q[0]))
    q[:,:,0]*=(desired*np.linalg.det(q))[:,None]
    return torch.tensor(q[0] if n is None else q,dtype=dtype)
def apply(g,x,kind='vector'):
    if isinstance(kind,(tuple,list)):return tuple(apply(g,v,k) for v,k in zip(x,kind))
    if kind in ('scalar','invariant'):return x
    if isinstance(x,np.ndarray):
        g=np.asarray(g); y=x@g.T
        return y*np.linalg.det(g) if kind=='pseudovector' else y
    g=torch.as_tensor(g,dtype=x.dtype,device=x.device);y=x@g.transpose(-1,-2)
    return y*torch.linalg.det(g) if kind=='pseudovector' else y
def _err(a,b):
    if isinstance(a,(list,tuple)):return max(_err(x,y) for x,y in zip(a,b))
    a=torch.as_tensor(a);b=torch.as_tensor(b)
    if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return float('inf')
    if a.numel()==0:return 0.
    return float((a-b).abs().max()/max(1.,float(a.abs().max()),float(b.abs().max())))
def report(name,error,tol,details=''):
    return f"{'PASS' if float(error)<=tol else 'FAIL'} {name}: {float(error):.3e} (tol {tol:.1e}) {details}".strip()
def _finish(name,error,tol):
    print(report(name,error,tol))
    if not np.isfinite(error) or error>tol:raise AssertionError(f"{name}: error {error:.3e} >= {tol:.3e}")
    return error
@torch.no_grad()
def check_equivariance(f,args,kinds,out_kind='vector',n_trials=8,tol=1e-10,proper=False,name='equivariance',seed=0,**kwargs):
    baseline=f(*args);err=0.
    for g in random_o3(n_trials,seed=seed,proper=proper):
        actual=f(*(apply(g,x,k) for x,k in zip(args,kinds))); expected=apply(g,baseline,out_kind);err=max(err,_err(actual,expected))
    return _finish(name,err,tol)
def check_invariance(f,args,kinds,**kwargs):return check_equivariance(f,args,kinds,out_kind='scalar',**kwargs)
@torch.no_grad()
def check_permutation(f,args,axis=1,mode='invariant',n_trials=5,tol=1e-10,name='permutation',seed=0,**kwargs):
    rng=np.random.default_rng(seed); base=f(*args); n=args[0].shape[axis];err=0.
    def perm(x,p):return np.take(x,p,axis=axis) if isinstance(x,np.ndarray) else x.index_select(axis,torch.as_tensor(p,device=x.device))
    for _ in range(n_trials):
        p=rng.permutation(n); a=f(*(perm(x,p) if x.ndim>axis and x.shape[axis]==n else x for x in args))
        err=max(err,_err(a,perm(base,p) if mode=='equivariant' else base))
    return _finish(name,err,tol)
def check_translation(f,points,positions,n_trials=5,tol=1e-10,name='translation',seed=0,**kwargs):
    rng=np.random.default_rng(seed);base=f(points,positions);err=0.
    for _ in range(n_trials):
        v=rng.normal(size=3)
        if torch.is_tensor(points):v=torch.as_tensor(v,dtype=points.dtype,device=points.device)
        err=max(err,_err(f(points+v,positions+v),base))
    return _finish(name,err,tol)
def span_residual(m,x,e):
    xx=torch.stack([x,e],dim=-1);coeff=torch.linalg.pinv(xx)@m.unsqueeze(-1)
    return (m-(xx@coeff).squeeze(-1)).norm(dim=-1)/m.norm(dim=-1).clamp_min(1e-15)
