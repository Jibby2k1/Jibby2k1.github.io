from dataclasses import dataclass
import numpy as np
@dataclass
class Result:
    q:np.ndarray
    residuals:list
    n_iter:int
    converged:bool
    history:list
def fp_residual(T,q):return float(np.linalg.norm(T(q)-q)/max(np.linalg.norm(q),1e-30))
def _solve(T,q,alpha,tol,max_iter,keep_history,callback,m=0,reg=1e-10):
    q=np.array(q,copy=True);rs=[];hist=[];qs=[];ts=[]
    for k in range(max_iter+1):
        t=T(q);r=float(np.linalg.norm(t-q)/max(np.linalg.norm(q),1e-30));rs.append(r)
        if keep_history:hist.append(q.copy())
        if callback is not None and callback(k,q,r) is False:break
        if r<=tol or k==max_iter or not np.isfinite(r):break
        qs.append(q.copy());ts.append(t.copy());qs=qs[-(m+1):];ts=ts[-(m+1):]
        if len(qs)==1:q=q+alpha*(t-q);continue
        R=np.stack([(b-a).ravel() for a,b in zip(qs,ts)],1); G=R.T@R+reg*np.eye(len(qs));one=np.ones(len(qs))
        try:c=np.linalg.solve(G,one);c=c/c.sum()
        except np.linalg.LinAlgError:c=one/len(one)
        q=sum(w*((1-alpha)*a+alpha*b) for w,a,b in zip(c,qs,ts))
    return Result(q,rs,k,r<=tol,hist)
def picard(T,q,alpha=1.,tol=1e-8,max_iter=100,keep_history=False,callback=None):return _solve(T,q,alpha,tol,max_iter,keep_history,callback)
def anderson(T,q,m=5,beta=1.,tol=1e-8,max_iter=100,reg=1e-10,keep_history=False,callback=None):return _solve(T,q,beta,tol,max_iter,keep_history,callback,m,reg)
