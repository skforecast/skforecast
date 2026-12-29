"""ARI between the partition with complete data and the partition with NaN, plus phase and stability tests."""
import numpy as np,pandas as pd,time
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from feats import feats
from feats2 import *
from skforecast.datasets import fetch_dataset
def load(ds):
    if ds=="m4": d=fetch_dataset("m4_hourly",verbose=False); return np.array([g["value"].to_numpy(float)[-600:] for _,g in d.groupby("series_id")]),24
    W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)].iloc[-600:]; W=W.loc[:,W.notna().all()&(W.std()>1e-6)]; return W.to_numpy(float).T.copy(),7
interp=lambda X:pd.DataFrame(X.T).interpolate(limit_direction="both").to_numpy().T
def mask_kmeans(Z,k,n_init=5,iters=50,seed=0):
    ok=np.isfinite(Z); V=np.where(ok,Z,0.); best=(np.inf,None); r=np.random.default_rng(seed); nobs=ok.sum(1)
    def dist(C): return ((V**2).sum(1)[:,None]-2*V@C.T+ok@(C**2).T)/nobs[:,None]
    for _ in range(n_init):
        C=V[[r.integers(len(V))]]
        for _ in range(k-1):
            p=np.maximum(dist(C).min(1),0); C=np.r_[C,V[[r.choice(len(V),p=p/p.sum())]]]
        old=None
        for _ in range(iters):
            D=dist(C); l=D.argmin(1)
            if old is not None and (l==old).all(): break
            old=l
            for c in range(k):
                if (l==c).any():
                    n=ok[l==c].sum(0); C[c]=np.where(n>0,V[l==c].sum(0)/np.maximum(n,1),0)
        v=D.min(1)@nobs
        if v<best[0]: best=(v,l)
    return best[1]
km=lambda A,s=0,n=10:KMeans(6,n_init=n,random_state=s).fit_predict(A)
fb=lambda X,m,ph=None:combine(*features(X,m,ph),"blocks")
for ds in ("m4","bdg"):
    X,m=load(ds); n,T=X.shape; print(ds,X.shape)
    F0=fb(X,m); lf=km(F0); le=km(zsn(X)); r=np.random.default_rng(1)
    print(" ceiling (another seed): features %.2f euclid %.2f masked-vs-sklearn %.2f"%(ari(lf,km(F0,1)),ari(le,km(zsn(X),1)),ari(le,mask_kmeans(zsn(X),6,10))))
    def rnd(p): return lambda:np.where(r.random((n,T))<p,np.nan,X)
    def gap(L,frac=1.):
        def f():
            Y=X.copy()
            for i in range(n):
                if r.random()<frac: a=r.integers(0,T-L); Y[i,a:a+L]=np.nan
            return Y
        return f
    def start(p):
        def f():
            Y=X.copy()
            for i in range(n): Y[i,:r.integers(0,int(T*p))]=np.nan
            return Y
        return f
    for name,g in {"5% random":rnd(.05),"20% random":rnd(.2),"gap 60":gap(60),"gap 180":gap(180),"late start 0-50%":start(.5)}.items():
        Y=g(); I=interp(Y)
        print(f" {name:17s} features nan-aware {ari(lf,km(fb(Y,m))):.2f} | features interp {ari(lf,km(fb(I,m))):.2f} | euclid interp {ari(le,km(zsn(I))):.2f} | euclid masked {ari(le,mask_kmeans(zsn(Y),6,10)):.2f}",flush=True)
    # phase: every series ends 0..m-1 steps earlier
    cut=r.integers(0,m,n); L=T-m
    A=np.array([X[i,m-c:T-c] for i,c in enumerate(cut)])          # aligned by position
    B=X.copy(); 
    for i,c in enumerate(cut): B[i,T-c:]=np.nan if c else B[i,T-c:]
    print(f" different end dates: by position {ari(lf,km(fb(A,m))):.2f} | by index {ari(lf,km(fb(B,m))):.2f}")
    for ni in (1,3,10):
        for nm,M in (("features",F0),("euclid",zsn(X))):
            t=time.time(); P=[km(M,s,ni) for s in range(10)]; t=(time.time()-t)/10
            print(f" n_init={ni} {nm}: mean ARI between seeds {np.mean([ari(P[i],P[j]) for i in range(10) for j in range(i)]):.2f}, {1000*t:.0f} ms")
