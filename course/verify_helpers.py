"""Small CPU smoke checks; use python verify_helpers.py from this folder."""
import numpy as np
import torch
from course_utils import toy_data as td, models, attention, refinement, fixed_point, training, shielding
from course_utils.equivariance import check_equivariance, check_permutation
torch.manual_seed(2);torch.set_num_threads(1)
s=td.make_snapshot(n_particles=16,box=6,seed=2)
p,w=td.surface_points(s.positions,s.config.radius,s.config.lebedev_order,s.grid)
assert np.max(np.abs(np.einsum('l,nli->ni',w,s.field(p.reshape(-1,3)).reshape(s.n,-1,3))-s.velocity))<1e-10
T=refinement.exact_map(s)
assert fixed_point.fp_residual(T,s.slip)<1e-10
r=fixed_point.anderson(T,s.velocity-s.backflow,m=3,beta=.5,max_iter=100)
assert r.converged and np.allclose(r.q,s.slip,atol=1e-6)
data=td.make_dataset([s],n_points=32,M=8,state='true');args=tuple(data[k] for k in ['scalars','e_j','x_fj'])
for model in [models.MiniA0(8,2).double(),models.PairMLP(8,2).double(),models.MiniB(8,2,2).double()]:
    check_equivariance(model,args,('scalar','vector','vector'))
    check_permutation(model,args)
plain=models.MiniA0(8,2).double();e3=models.MiniA0E3nn(8,2).double();models.copy_parameters(plain,e3)
assert torch.allclose(plain(*args),e3(*args),atol=1e-11,rtol=1e-11)
q=torch.randn(2,4,5,dtype=torch.float64)
out=attention.attention(q,q,q); assert torch.allclose(out,torch.nn.functional.scaled_dot_product_attention(q,q,q),atol=1e-12)
assert attention.attention(q,q,q,mask=torch.zeros(4,4,dtype=torch.bool)).abs().max()==0
s1,e,x=args
target=shielding.shielded_target(s1,e,x);idx=data['idx'].numpy()
for i in range(len(x)):
    pos=s.positions[idx[i]]; pt=data['points'][i].numpy()
    factor=td.shielding_factor(pt[None],pos,.95,1.)[0]
    G=td.stokes_sphere_matrix(pt-pos,s.config.radius,s.config.screening_length)
    assert np.max(np.abs(target[i].numpy()-np.einsum('n,nij,nj->i',factor,G,s.slip[idx[i]])))<1e-10
m=models.MiniA0(8,2).double();h=training.train(m,data,epochs=2,batch=16,verbose=False);assert len(h['train'])==2 and torch.isfinite(training.predict(m,data)).all()
print('PASS: surface condition, fixed-point solve, O(3) and permutation checks, e3nn parity, attention/masking, shielding, training.')
