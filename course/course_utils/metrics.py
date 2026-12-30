"""Evaluation conventions shared by the course examples."""
import numpy as np
import torch
def _np(x):return np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x,dtype=np.float64)
def _pair(pred,target):
    p,t=map(_np,(pred,target))
    if p.shape!=t.shape or not p.size:raise ValueError("Prediction and target must have the same nonempty shape")
    return p,t
def _ratio(pred,target):
    p,t=_pair(pred,target)
    sse=np.sum((p-t)**2);sst=np.sum((t-t.mean(axis=0))**2)
    return float(sse/sst) if sst>0 else float('nan')
def r2(pred,target):
    """Pooled R² after centring each output component over samples."""
    return 1-_ratio(pred,target)
def nrmse(pred,target):
    """Standard-deviation normalisation: sqrt(SSE/SST), not range normalisation."""
    return float(np.sqrt(_ratio(pred,target)))
def rmse(pred,target):
    p,t=_pair(pred,target);return float(np.sqrt(np.mean((p-t)**2)))
