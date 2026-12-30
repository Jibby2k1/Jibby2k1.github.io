import numpy as np
import torch
def _np(x):return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def r2(pred,target):
    p,t=map(_np,(pred,target)); return float(1-np.sum((p-t)**2)/max(np.sum((t-t.mean(axis=0))**2),1e-30))
def nrmse(pred,target):return float(np.sqrt(max(0,1-r2(pred,target))))
def rmse(pred,target):
    p,t=map(_np,(pred,target));return float(np.sqrt(np.mean((p-t)**2)))
