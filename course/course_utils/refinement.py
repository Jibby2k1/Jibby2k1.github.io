import numpy as np
import torch
from . import toy_data as td
def exact_map(snap):
    A=td.interaction_matrix(snap.positions,snap.config,snap.grid); qb=snap.velocity-snap.backflow
    return lambda q:qb-(A@np.asarray(q).ravel()).reshape(qb.shape)
def picard_map(model,snap,q_base,M=32):
    pts,w=td.surface_points(snap.positions,snap.config.radius,snap.config.lebedev_order,snap.grid);n,l=pts.shape[:2];p=next(model.parameters())
    @torch.no_grad()
    def T(q):
        inp=td.neighbour_inputs(pts.reshape(-1,3),snap.positions,q,snap.phi_local,snap.density_ratio,M,exclude=np.repeat(np.arange(n),l))
        out=model(*(inp[k].to(p.device,p.dtype) for k in ('scalars','e_j','x_fj'))).cpu().numpy().reshape(n,l,3)
        return q_base-np.einsum('l,nli->ni',w,out)
    return T
