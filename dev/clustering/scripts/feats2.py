"""NaN-aware features, with the seasonal phase taken from the index."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
NAMES=["trend_strength","seasonal_strength","acf_1","acf_season","acf_diff1","slope","cv","zeros","max_abs"]
def zsn(X):
    s=np.nanstd(X,1,keepdims=True); s=np.where(s<1e-8,1,s); return (X-np.nanmean(X,1,keepdims=True))/s
def acn(A,l):
    a,b=A[:,l:],A[:,:-l]; p=a*b; return np.nan_to_num(np.nanmean(p,1)/np.maximum(np.nanmean(A**2,1),1e-9))
def movavg(Z,m):
    ok=np.isfinite(Z); V=np.where(ok,Z,0); k=np.ones(m)
    num=np.array([np.convolve(v,k,"valid") for v in V]); den=np.array([np.convolve(o*1.,k,"valid") for o in ok])
    return np.where(den>=m/2,num/np.maximum(den,1),np.nan)
def features(X,m,phase=None):
    """X (n,T) aligned on the same index; phase (T,) position in the season."""
    n,T=X.shape; phase=np.arange(T)%m if phase is None else phase
    Z=zsn(X); o=m//2; tr=movavg(Z,m); Zm=Z[:,o:o+tr.shape[1]]; ph=phase[o:o+tr.shape[1]]; det=Zm-tr
    S=np.stack([np.nanmean(det[:,ph==p],1) for p in range(m)],1); S=np.nan_to_num(S); S-=S.mean(1,keepdims=True)
    R=det-S[:,ph]; vr=np.nanvar(R,1)
    ts=np.clip(1-vr/np.maximum(np.nanvar(tr+R,1),1e-9),0,1); ss=np.clip(1-vr/np.maximum(np.nanvar(det,1),1e-9),0,1)
    t=np.linspace(-1,1,T); cv=np.nanstd(X,1)/np.maximum(np.abs(np.nanmean(X,1)),1e-9)
    F=np.c_[ts,ss,acn(Z,1),acn(Z,m),acn(np.diff(Z,axis=1),1),np.nanmean(Z*t,1),np.log1p(cv),(X==0).sum(1)/np.isfinite(X).sum(1),np.nanmax(np.abs(Z),1)]
    return S,np.nan_to_num(F)
def std(a,clip=4): s=a.std(0); s=np.where(s<1e-9,1,s); return np.clip((a-a.mean(0))/s,-clip,clip)
def combine(S,F,how):
    p=S.shape[1]; q=F.shape[1]; Fs=std(F); block=lambda A:A/np.sqrt(np.maximum(A.var(0).sum(),1e-9))
    if how=="proto": return np.c_[S,Fs/np.sqrt(q)*1.5]
    if how=="equal": return np.c_[std(S),Fs]
    if how=="blocks": return np.c_[block(S),block(Fs)]
    if how=="scalars": return Fs
    if how=="profile": return S
