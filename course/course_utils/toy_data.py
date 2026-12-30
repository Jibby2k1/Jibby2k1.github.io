"""Synthetic toy suspension, reconstructed from the published course equations."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.integrate import lebedev_rule
from scipy.spatial.distance import cdist
from scipy.special import expit
import torch

@dataclass(frozen=True)
class ToyConfig:
    n_particles:int=96
    box:float=8.
    radius:float=.5
    screening_length:float|None=1.
    phi_radius:float=2.
    settling_direction:tuple=(0.,-1.,0.)
    density_ratio:float=2.
    backflow:bool=True
    self_consistent:bool=True
    lebedev_order:int=11
    shielding:float=0.
    shield_width:float=1.
    @property
    def volume_fraction(self):
        return self.n_particles*4*np.pi*self.radius**3/(3*self.box**3)

def lebedev_sphere(order=11):
    x,w=lebedev_rule(order); return x.T,w/w.sum()

def surface_points(positions,a,order=11,grid=None):
    x,w=lebedev_sphere(order)
    if grid is not None:x=x@np.asarray(grid).T
    return np.asarray(positions)[:,None,:]+a*x[None],w

def stokes_sphere_matrix(x,a=.5,screening_length=None):
    x=np.asarray(x,dtype=float); r=np.linalg.norm(x,axis=-1); rr=np.maximum(r,a)
    h=x/np.maximum(r[...,None],1e-30); hh=h[..., :,None]*h[...,None,:]; I=np.eye(3)
    A=(3*a/(4*rr))[...,None,None]*(I+hh)+(a**3/(4*rr**3))[...,None,None]*(I-3*hh)
    if screening_length is not None:A*=np.exp(-(rr-a)/screening_length)[...,None,None]
    return np.where((r<=a)[...,None,None],I,A)

def stokes_sphere_velocity(x,s,a=.5,screening_length=None):
    return np.einsum('...ij,...j->...i',stokes_sphere_matrix(x,a,screening_length),s)

def shielding_factor(points,positions,sigma,width,tau=.1):
    x=np.asarray(points)[:,None,:]-np.asarray(positions)[None,:,:]
    o=x[:,:,None,:]-x[:,None,:,:]; r2=np.maximum((x*x).sum(-1),1e-30)
    t=(o*x[:,:,None,:]).sum(-1)/r2[:,:,None]
    d2=np.maximum((o*o).sum(-1)-t*t*r2[:,:,None],0)
    w=np.exp(-d2/width**2)*expit(t/tau)*expit((1-t)/tau)
    i=np.arange(x.shape[1]);w[:,i,i]=0
    return np.prod(1-sigma*w,axis=-1)

def _pair_matrices(points,positions,cfg):
    points=np.asarray(points);positions=np.asarray(positions)
    G=stokes_sphere_matrix(points[:,None,:]-positions[None],cfg.radius,cfg.screening_length)
    if cfg.shielding:G*=shielding_factor(points,positions,cfg.shielding,cfg.shield_width)[...,None,None]
    return G

def local_volume_fraction(positions,a,phi_radius):
    return (cdist(positions,positions)<=phi_radius).sum(1)*(a/phi_radius)**3

def interaction_matrix(positions,cfg,grid=None):
    positions=np.asarray(positions); n=len(positions); pts,w=surface_points(positions,cfg.radius,cfg.lebedev_order,grid)
    mats=np.empty((n,3,n,3))
    for i,p in enumerate(pts):
        G=_pair_matrices(p,positions,cfg); G[:,i]=0
        mats[i]=np.einsum('l,lnij->inj',w,G)
    return mats.reshape(3*n,3*n)

def solve_slip(positions,velocity,ub,cfg,grid=None):
    qb=np.asarray(velocity)-ub
    if not cfg.self_consistent:return qb
    A=interaction_matrix(positions,cfg,grid)
    return np.linalg.solve(np.eye(A.shape[0])+A,qb.ravel()).reshape(-1,3)

@dataclass
class ToySnapshot:
    positions:np.ndarray
    velocity:np.ndarray
    slip:np.ndarray
    backflow:np.ndarray
    phi_local:np.ndarray
    config:ToyConfig
    grid:np.ndarray|None=None
    def __post_init__(self):
        if self.grid is None:self.grid=np.eye(3)
    @property
    def n(self):return len(self.positions)
    @property
    def density_ratio(self):return self.config.density_ratio
    def field(self,points):
        p=np.asarray(points); shape=p.shape; p=p.reshape(-1,3)
        return np.concatenate([np.einsum('pnij,nj->pi',_pair_matrices(q,self.positions,self.config),self.slip)+self.backflow for q in np.array_split(p,max(1,(len(p)+255)//256))]).reshape(shape)
    def exterior_mask(self,points,margin=0.):return cdist(np.asarray(points),self.positions).min(1)>self.config.radius+margin
    def sample_exterior(self,n,rng=None,box_margin=1.):
        rng=np.random.default_rng(rng); out=[]; count=0
        while count<n:
            p=rng.uniform(box_margin,self.config.box-box_margin,(max(64,2*(n-count)),3)); p=p[cdist(p,self.positions).min(1)>self.config.radius]
            out.append(p);count+=len(p)
        return np.concatenate(out)[:n]
    def exterior_mean(self):
        return self.field(self.sample_exterior(4000,rng=12345,box_margin=1)).mean(0)
    def rotated(self,g):
        g=np.asarray(g); c=self.config.box/2
        pos=(self.positions-c)@g.T+c
        grid=g if self.grid is None else g@self.grid
        v=self.velocity@g.T; ub=self.backflow@g.T
        slip=solve_slip(pos,v,ub,self.config,grid)
        phi=local_volume_fraction(pos,self.config.radius,self.config.phi_radius)
        return ToySnapshot(pos,v,slip,ub,phi,self.config,grid)

def make_snapshot(cfg=None,seed=0,**kwargs):
    cfg=replace(cfg or ToyConfig(),**kwargs); rng=np.random.default_rng(seed)
    pos=[]
    for _ in range(cfg.n_particles):
        for attempt in range(200000):
            p=rng.uniform(cfg.radius,cfg.box-cfg.radius,3)
            if not pos or np.min(np.linalg.norm(np.asarray(pos)-p,axis=1))>2*cfg.radius:pos.append(p);break
        else:raise ValueError("Cannot pack requested particles")
    pos=np.array(pos); v=np.asarray(cfg.settling_direction)+.2*rng.normal(size=pos.shape)
    phi=cfg.volume_fraction; ub=-phi/(1-phi)*v.mean(0) if cfg.backflow else np.zeros(3)
    slip=solve_slip(pos,v,ub,cfg)
    return ToySnapshot(pos,v,slip,ub,local_volume_fraction(pos,cfg.radius,cfg.phi_radius),cfg)

def make_snapshots(n,cfg=None,seed0=0,**kwargs):return [make_snapshot(cfg,seed=seed0+i,**kwargs) for i in range(n)]

def frame_shift(snap,frame):
    if frame=='lab':return np.zeros(3)
    if frame=='backflow':return snap.backflow
    if frame=='exterior':return snap.exterior_mean()
    raise ValueError(frame)

def neighbour_inputs(points,positions,states,phi,density_ratio,M,exclude=None,dtype=torch.float64):
    p=np.asarray(points); r=np.asarray(positions); d=cdist(p,r)
    if exclude is not None:d[np.arange(len(p)),np.asarray(exclude)]=np.inf
    M=min(M,len(r)-(exclude is not None)); idx=np.argsort(d,axis=1)[:,:M]; state=np.asarray(states)[idx]; norm=np.linalg.norm(state,axis=-1)
    s=np.stack([norm,np.broadcast_to(density_ratio,norm.shape),np.asarray(phi)[idx]],-1)
    return {k:torch.as_tensor(v) if k=='idx' else torch.as_tensor(v,dtype=dtype) for k,v in dict(scalars=s,e_j=state/np.maximum(norm[...,None],1e-30),x_fj=p[:,None,:]-r[idx],idx=idx).items()}

def make_dataset(snaps,n_points=1000,M=16,frame='exterior',state='base',seed=0,dtype=torch.float64):
    out={k:[] for k in ['scalars','e_j','x_fj','y','snapshot','idx','points']}; rng=np.random.default_rng(seed)
    for sid,s in enumerate(snaps):
        shift=frame_shift(s,frame); p=s.sample_exterior(n_points,rng); q=s.slip if state=='true' else s.velocity-shift
        inp=neighbour_inputs(p,s.positions,q,s.phi_local,s.density_ratio,M)
        for k,v in inp.items():out[k].append(v if not v.is_floating_point() else v.to(dtype))
        out['y'].append(torch.as_tensor(s.field(p)-shift,dtype=dtype));out['snapshot'].append(torch.full((n_points,),sid));out['points'].append(torch.as_tensor(p,dtype=dtype))
    return {k:torch.cat(v) for k,v in out.items()}

def slice_grid(snap,axis='z',value=None,n=80):
    z='xyz'.index(axis); others=[i for i in range(3) if i!=z]; t=np.linspace(0,snap.config.box,n); x,y=np.meshgrid(t,t); p=np.zeros((n*n,3))
    p[:,others[0]]=x.ravel();p[:,others[1]]=y.ravel();p[:,z]=snap.config.box/2 if value is None else value
    mask=cdist(p,snap.positions).min(1)>snap.config.radius
    return p,mask,[0,snap.config.box,0,snap.config.box],others
