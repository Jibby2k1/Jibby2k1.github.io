"""Small CPU smoke checks; use python verify_helpers.py from this folder."""
import numpy as np
import torch
import matplotlib.pyplot as plt
from course_utils import toy_data as td, models, attention, refinement, fixed_point, training, shielding, metrics, plotting
from course_utils.equivariance import check_equivariance, check_permutation, random_o3
torch.manual_seed(2);torch.set_num_threads(1)
s=td.make_snapshot(n_particles=16,box=6,seed=2)
p,w=td.surface_points(s.positions,s.config.radius,s.config.lebedev_order,s.grid)
assert np.max(np.abs(np.einsum('l,nli->ni',w,s.field(p.reshape(-1,3)).reshape(s.n,-1,3))-s.velocity))<1e-10
g=random_o3(seed=19).numpy();sg=s.rotated(g)
assert np.allclose(sg.slip,s.slip@g.T,rtol=1e-10,atol=1e-10)
assert np.allclose(sg.field((p.reshape(-1,3)-s.config.box/2)@g.T+s.config.box/2),s.field(p.reshape(-1,3))@g.T,rtol=1e-10,atol=1e-10)
T=refinement.exact_map(s)
assert fixed_point.fp_residual(T,s.slip)<1e-10
r=fixed_point.anderson(T,s.velocity-s.backflow,m=3,beta=.5,max_iter=100)
assert r.converged and np.allclose(r.q,s.slip,atol=1e-6)
data=td.make_dataset([s],n_points=32,M=8,state='true');args=tuple(data[k] for k in ['scalars','e_j','x_fj'])
for model in [models.MiniA0(8,2).double(),models.PairMLP(8,2).double(),models.MiniB(8,2,2).double()]:
    check_equivariance(model,args,('scalar','vector','vector'))
    check_permutation(model,args)
probe=models.MiniB(8,2,2).double()
with torch.no_grad():probe(*args)
weights=probe.attention_weights()
assert len(weights)==2 and all(w.shape==(32,2,8,8) and not w.requires_grad and torch.allclose(w.sum(-1),torch.ones_like(w.sum(-1)),atol=1e-12) for w in weights)
fig,ax=plotting.draw_vectors_2d({'x':np.array([1.,0.]),'y':np.array([0.,1.])})
assert ax.get_xlim()[1]>1 and ax.get_ylim()[1]>1
fig,ax=plotting.attention_heatmap(np.eye(2),xlabel='Key',ylabel='Query',cbar_label='Weight')
assert (ax.get_xlabel(),ax.get_ylabel(),fig.axes[-1].get_ylabel())==('Key','Query','Weight')
fig,ax=plotting.learning_curves({'one':[1.,2.,3.]})
assert np.array_equal(ax.lines[0].get_xdata(),[1,2,3])
plt.close('all')
plain=models.MiniA0(8,2).double();e3=models.MiniA0E3nn(8,2).double();models.copy_parameters(plain,e3)
assert torch.allclose(plain(*args),e3(*args),atol=1e-11,rtol=1e-11)
q=torch.randn(2,4,5,dtype=torch.float64)
out=attention.attention(q,q,q); assert torch.allclose(out,torch.nn.functional.scaled_dot_product_attention(q,q,q),atol=1e-12)
assert attention.attention(q,q,q,mask=torch.zeros(4,4,dtype=torch.bool)).abs().max()==0
qs=q.detach().clone().requires_grad_();ks=q.detach().clone().requires_grad_();vs=q.detach().clone().requires_grad_()
mask=torch.ones(4,4,dtype=torch.bool);mask[0]=False
masked=attention.attention(qs,ks,vs,mask=mask)
assert masked[:,0].abs().max()==0
masked.square().sum().backward()
assert all(torch.isfinite(x.grad).all() for x in (qs,ks,vs)) and qs.grad[:,0].abs().max()==0
print('Expected rejection: nonfinite output')
try:
    check_equivariance(lambda z:z*float('nan'),(q,),("scalar",),out_kind="scalar")
except AssertionError:pass
else:raise AssertionError("Nonfinite values must never pass a symmetry check")
inp32=td.neighbour_inputs(data['points'].numpy(),s.positions,s.slip,s.phi_local,s.density_ratio,8,dtype=torch.float32)
assert inp32['scalars'].dtype==torch.float32 and inp32['idx'].dtype==torch.int64
assert training.predict(plain,inp32).shape==(len(inp32['scalars']),3)
try: training.split_by_snapshot(data,[0],[0])
except ValueError:pass
else:raise AssertionError("Overlapping train/test snapshots must be rejected")
assert np.isnan(metrics.r2([1.,1.],[1.,1.])) and np.isnan(metrics.nrmse([1.,1.],[1.,1.]))
yy=np.array([[0.,1.],[2.,3.],[4.,5.]])
pp=yy+.1
assert abs(metrics.nrmse(pp,yy)**2-(1-metrics.r2(pp,yy)))<1e-12
s1,e,x=args
# This is an aggregate non-additivity check with fixed attributes, not a
# measurement of how a physical particle's velocity or volume fraction changes.
two_x=torch.tensor([[[4.,0.,0.],[2.,0.,0.]]],dtype=torch.float64)
two_e=torch.tensor([[[0.,1.,0.],[0.,1.,0.]]],dtype=torch.float64)
two_s=torch.ones((1,2,3),dtype=torch.float64)
a=shielding.shielded_target(two_s,two_e,two_x)
b=sum(shielding.shielded_target(two_s[:,i:i+1],two_e[:,i:i+1],two_x[:,i:i+1]) for i in range(2))
assert (a-b)[0,1]<-1e-6
target=shielding.shielded_target(s1,e,x);idx=data['idx'].numpy()
for i in range(len(x)):
    pos=s.positions[idx[i]]; pt=data['points'][i].numpy()
    factor=td.shielding_factor(pt[None],pos,.95,1.)[0]
    G=td.stokes_sphere_matrix(pt-pos,s.config.radius,s.config.screening_length)
    assert np.max(np.abs(target[i].numpy()-np.einsum('n,nij,nj->i',factor,G,s.slip[idx[i]])))<1e-10
m=models.MiniA0(8,2).double();h=training.train(m,data,epochs=2,batch=16,verbose=False);assert len(h['train'])==len(h['seconds'])==2 and 0<h['seconds'][0]<=h['seconds'][1] and torch.isfinite(training.predict(m,data)).all()
print('PASS: surface condition and re-solve on rotation, fixed-point solve, symmetry and nonfinite rejection, e3nn parity, attention/masking gradients, shielding, disjoint splits, metrics and training.')
