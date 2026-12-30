import time
import torch
def split_by_snapshot(data,train_ids,test_ids):
    train_ids,test_ids=torch.as_tensor(train_ids).reshape(-1).tolist(),torch.as_tensor(test_ids).reshape(-1).tolist()
    if set(train_ids)&set(test_ids):raise ValueError("Train and test snapshots overlap")
    def sub(ids):
        m=torch.isin(data['snapshot'],torch.as_tensor(ids,device=data['snapshot'].device));return {k:v[m] for k,v in data.items()}
    return sub(train_ids),sub(test_ids)
def _args(data,i,device,dtype):return [data[k][i].to(device=device,dtype=dtype) for k in ('scalars','e_j','x_fj')]
@torch.no_grad()
def predict(model,data,batch=256):
    p=next(model.parameters());model.eval();return torch.cat([model(*_args(data,slice(i,i+batch),p.device,p.dtype)).cpu() for i in range(0,len(data['scalars']),batch)])
def train(model,data,epochs=20,lr=.001,batch=64,seed=0,val=None,verbose=True,log_every=5,augment=None,**kwargs):
    p=next(model.parameters());opt=torch.optim.Adam(model.parameters(),lr=lr);rng=torch.Generator().manual_seed(seed);h={'train':[],'val':[],'seconds':[]};h['loss']=h['train'];n=len(data['y']);t0=time.perf_counter()
    for ep in range(epochs):
        model.train();losses=0.
        for i in torch.randperm(n,generator=rng).split(batch):
            x=_args(data,i,p.device,p.dtype);y=data['y'][i].to(p.device,p.dtype)
            if augment is not None:*x,y=augment(*x,y)
            opt.zero_grad();loss=(model(*x)-y).square().mean();loss.backward();opt.step();losses+=float(loss.detach())*len(i)
        h['train'].append(losses/n)
        if val is not None:h['val'].append(float((predict(model,val)-val['y']).square().mean()))
        h['seconds'].append(time.perf_counter()-t0)
        if verbose and ((ep+1)%log_every==0 or ep==0):print(f'epoch {ep+1}: MSE {h["train"][-1]:.6g}')
    return h
