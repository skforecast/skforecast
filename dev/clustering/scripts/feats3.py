"""Candidate features of the literature review, vectorized and ignoring NaN."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from feats2 import zsn,acn,movavg
def decomp(Z,m):
    T=Z.shape[1]; o=m//2; tr=movavg(Z,m); ph=np.arange(T)[o:o+tr.shape[1]]%m; det=Z[:,o:o+tr.shape[1]]-tr
    S=np.nan_to_num(np.stack([np.nanmean(det[:,ph==p],1) for p in range(m)],1)); S-=S.mean(1,keepdims=True)
    return tr,det,S,det-S[:,ph]
def poly(T): t=np.linspace(-1,1,T); q,_=np.linalg.qr(np.c_[np.ones(T),t,t**2]); return q[:,1]*np.sign(q[-1,1]),q[:,2]*np.sign(q[-1,2])
def tiles(Z,w): n,T=Z.shape; T=T//w*w; return Z[:,-T:].reshape(n,-1,w)
def longest_flat(Z):
    e=np.nanquantile(Z,np.arange(.1,1,.1),axis=1); b=np.stack([(Z>q[:,None]) for q in e]).sum(0); best=np.zeros(len(Z)); run=np.ones(len(Z))
    for t in range(1,Z.shape[1]): run=np.where(b[:,t]==b[:,t-1],run+1,1); best=np.maximum(best,run)
    return best/Z.shape[1]
def spectral_entropy(Z):
    P=np.abs(np.fft.rfft(np.nan_to_num(Z),axis=1))[:,1:]**2; P/=P.sum(1,keepdims=True).clip(1e-12); return -(P*np.log(P+1e-15)).sum(1)/np.log(P.shape[1])
def trailing(X):
    ok=np.isfinite(X); nz=ok&(X!=0); last=np.where(nz.any(1),X.shape[1]-1-nz[:,::-1].argmax(1),-1); return np.array([ok[i,l+1:].sum() for i,l in enumerate(last)])/ok.sum(1)
def funcs(X,m):
    Z=zsn(X); d=decomp(Z,m); tr,det,S,R=d; vr=np.nanvar(R,1); p1,p2=poly(X.shape[1]); D=np.diff(Z,axis=1); r2=(R-np.nanmean(R,1,keepdims=True))**2; nR=np.isfinite(R).sum(1)
    XN=np.where(X!=0,X,np.nan); n=np.isfinite(X).sum(1); med=np.nanmedian(Z,1,keepdims=True); rt=lambda v:np.sign(v)*np.sqrt(np.abs(v))
    return {
     "trend_strength":lambda:np.clip(1-vr/np.maximum(np.nanvar(tr+R,1),1e-9),0,1),
     "seasonal_strength":lambda:np.clip(1-vr/np.maximum(np.nanvar(det,1),1e-9),0,1),
     "linearity":lambda:np.nansum(Z*p1,1)/np.sqrt(n), "curvature":lambda:np.nansum(Z*p2,1)/np.sqrt(n),
     "spikiness":lambda:np.log(np.nanvar((vr[:,None]*(nR[:,None]-1)-r2)/(nR[:,None]-2),1)+1e-14),
     "stability":lambda:np.nanvar(np.nanmean(tiles(Z,m),2),1), "lumpiness":lambda:np.log1p(np.nanvar(np.nanvar(tiles(Z,m),2),1)),
     "entropy":lambda:spectral_entropy(Z),
     "acf_1":lambda:acn(Z,1), "acf_10":lambda:sum(acn(Z,l)**2 for l in range(1,11)), "acf_season":lambda:acn(Z,m),
     "acf_diff1":lambda:acn(D,1), "acf_resid1":lambda:acn(R,1),
     "crossing_points":lambda:(np.diff((Z>med).astype(int),axis=1)!=0).mean(1), "flat_spots":lambda:longest_flat(Z),
     "cv":lambda:np.log1p(np.nanstd(X,1)/np.maximum(np.abs(np.nanmean(X,1)),1e-9)), "zeros":lambda:(X==0).sum(1)/n,
     "adi":lambda:np.log(n/np.maximum((np.isfinite(XN)).sum(1),1)), "cv2_nonzero":lambda:np.log1p((np.nanstd(XN,1)/np.maximum(np.abs(np.nanmean(XN,1)),1e-9))**2),
     "trailing_zeros":lambda:trailing(X), "skewness":lambda:rt(np.nanmean(Z**3,1)), "kurtosis":lambda:np.log(np.nanmean(Z**4,1)+1e-9), "max_abs":lambda:np.log(np.nanmax(np.abs(Z),1)+1e-9),
    },S,Z
def table(X,m):
    f,S,Z=funcs(X,m); return {k:np.nan_to_num(g()) for k,g in f.items()},S
