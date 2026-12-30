import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
from .toy_data import slice_grid
PALETTE=['#286c88','#ce744e','#489c83','#8c72b1','#b6974c','#b25978','#577c97','#808080']
INK='#233342';GRID='#dfe5e9';SOLID='#e0e4e7';SOLID_EDGE='#788895'
CMAP_SEQUENTIAL=mpl.colormaps['viridis'];CMAP_DIVERGING=mpl.colormaps['RdBu_r']
def set_style():
    mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,
                         'axes.prop_cycle':mpl.cycler(color=PALETTE),'savefig.transparent':True})
def _np(x):return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def _ax(ax):return plt.subplots() if ax is None else (ax.figure,ax)
def particles_3d(positions,velocity=None,ax=None,scale=1.,box=None,title='',**kwargs):
    if ax is None:fig=plt.figure();ax=fig.add_subplot(projection='3d')
    else:fig=ax.figure
    p=_np(positions);ax.scatter(*p.T,s=14,color=SOLID_EDGE)
    if velocity is not None:ax.quiver(*p.T,*_np(velocity).T,length=scale,color=PALETTE[0])
    if box is not None:ax.set(xlim=(0,box),ylim=(0,box),zlim=(0,box))
    ax.set_title(title);return fig,ax
def field_slice(snap,axis='z',value=None,n=80,ax=None,streamlines=False,title='',field_fn=None,values=None,vmax=None,vmin=0,colorbar=True,cmap=CMAP_SEQUENTIAL,**kwargs):
    fig,ax=_ax(ax);p,mask,extent,others=slice_grid(snap,axis,value,n)
    component=kwargs.get('component')
    if values is None:
        vec=np.full((len(p),3),np.nan);vec[mask]=(field_fn or snap.field)(p[mask])
    else:vec=_np(values).copy()
    if vec.ndim==2 and vec.shape[-1]==3:
        v=vec[:,component] if component is not None else np.linalg.norm(vec[:,others],axis=-1)
    else:v=vec.ravel()
    if len(v)==mask.sum():
        full=np.full(len(mask),np.nan);full[mask]=v;v=full
    v=np.array(v,dtype=float);v[~mask]=np.nan;vg=v.reshape(n,n)
    if component is not None:
        cmap=CMAP_DIVERGING;vmax=np.nanmax(np.abs(v)) if vmax is None else vmax;vmin=-vmax
    im=ax.imshow(vg,origin='lower',extent=extent,vmin=vmin,vmax=vmax,cmap=cmap)
    if streamlines and vec.ndim==2 and vec.shape[-1]==3:
        t=np.linspace(0,snap.config.box,n);a,b=vec[:,others].T.copy();a[~mask]=np.nan;b[~mask]=np.nan;ax.streamplot(t,t,a.reshape(n,n),b.reshape(n,n),color=INK,density=.9,linewidth=.6)
    z='xyz'.index(axis);value=snap.config.box/2 if value is None else value
    for c in snap.positions:
        dz=abs(c[z]-value)
        if dz<snap.config.radius:ax.add_patch(plt.Circle(c[others],np.sqrt(snap.config.radius**2-dz**2),fc=SOLID,ec=SOLID_EDGE))
    if colorbar:fig.colorbar(im,ax=ax)
    ax.set_title(title);return fig,ax,vec
def parity_plot(pred,target,ax=None,title='',labels=None,**kwargs):
    fig,ax=_ax(ax);p,t=_np(pred),_np(target);p=p.reshape(len(p),-1);t=t.reshape(len(t),-1)
    for i in range(p.shape[-1]):ax.scatter(t[:,i],p[:,i],s=7,alpha=.35,label=labels[i] if labels else None)
    lo=min(p.min(),t.min());hi=max(p.max(),t.max());ax.plot([lo,hi],[lo,hi],color=INK,ls='--');ax.set(xlabel='target',ylabel='prediction',title=title)
    if labels:ax.legend()
    return fig,ax
def residual_plot(runs,ax=None,title='',**kwargs):
    fig,ax=_ax(ax)
    for k,r in runs.items():ax.semilogy(r.residuals,label=k)
    ax.set(xlabel='iteration',ylabel='relative residual',title=title);ax.legend();return fig,ax
def learning_curves(hists,ax=None,key='train',title='',**kwargs):
    fig,ax=_ax(ax)
    for k,v in hists.items():
        loss=v[key] if isinstance(v,dict) else v
        ax.plot(np.arange(1,len(loss)+1),loss,label=k)
    ax.set(xlabel='epoch',ylabel='MSE',title=title);ax.legend();return fig,ax
def attention_heatmap(w,ax=None,labels=None,title='',vmin=0,vmax=None,colorbar=True,cmap=CMAP_SEQUENTIAL,
                      xlabel='',ylabel='',cbar_label='',**kwargs):
    fig,ax=_ax(ax);im=ax.imshow(_np(w),vmin=vmin,vmax=vmax,cmap=cmap,interpolation='nearest')
    if labels is not None:ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels)
    if colorbar:fig.colorbar(im,ax=ax,label=cbar_label)
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(False);return fig,ax
def draw_vectors_2d(vectors,ax=None,title='',**kwargs):
    fig,ax=_ax(ax);limit=0.
    for i,(k,v) in enumerate(vectors.items()):
        v=_np(v);limit=max(limit,float(np.max(np.abs(v[:2]))))
        ax.quiver(0,0,*v[:2],angles='xy',scale_units='xy',scale=1,color=PALETTE[i%len(PALETTE)],label=k)
    # quiver autoscaling alone considers the arrow origins (all zero), not the ends.
    limit=1.15*limit if limit>0 else 1.
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),title=title)
    ax.set_aspect('equal');ax.legend();return fig,ax
