"""k-DBA with series that start on different dates: three ways to place the window. python lengths.py <m4, bdg, m5 or synth>
widen: w + length difference. slant: band along the diagonal between both lengths. dates: the series is compared
with the centroid on its own dates, so both have the same length."""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np
from numba import njit,prange
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
@njit(cache=True)
def acc(x,c,w,slant):
    n=len(x); m=len(c); D=np.full((n+1,m+1),np.inf); D[0,0]=0; q=m/n if slant else 1.
    if not slant: w=max(w,abs(n-m))
    for i in range(1,n+1):
        for j in range(max(1,int(np.floor(i*q-w))),min(m,int(np.ceil(i*q+w)))+1): D[i,j]=(x[i-1]-c[j-1])**2+min(D[i-1,j-1],D[i-1,j],D[i,j-1])
    return D
@njit(cache=True)
def back(D,x,num,den):
    i,j=D.shape[0]-1,D.shape[1]-1
    while i>0 and j>0:
        num[j-1]+=x[i-1]; den[j-1]+=1; a=D[i-1,j-1]; b=D[i-1,j]; e=D[i,j-1]
        if a<=b and a<=e: i-=1; j-=1
        elif b<=e: i-=1
        else: j-=1
@njit(cache=True,parallel=True)
def assign(X,S,C,w,mode):
    n,k=len(X),len(C); lab=np.zeros(n,np.int64)
    for i in prange(n):
        best=np.inf
        for c in range(k):
            D=acc(X[i,S[i]:],C[c,S[i]:] if mode==2 else C[c],w,mode==1)
            if D[-1,-1]<best: best=D[-1,-1]; lab[i]=c
    return lab
@njit(cache=True,parallel=True)
def update(X,S,lab,C,w,mode):
    out=C.copy()
    for c in prange(len(C)):
        num=np.zeros(C.shape[1]); den=np.zeros(C.shape[1])
        for i in range(len(X)):
            if lab[i]==c:
                s=S[i] if mode==2 else 0; back(acc(X[i,S[i]:],C[c,s:],w,mode==1),X[i,S[i]:],num[s:],den[s:])
        for j in range(C.shape[1]):
            if den[j]>0: out[c,j]=num[j]/den[j]
    return out
def norm(X,S):
    Z=np.full(X.shape,np.nan)
    for i,s in enumerate(S): v=X[i,s:]; Z[i,s:]=(v-v.mean())/max(v.std(),1e-8)
    return Z
def fit(Z,S,C,w,mode,it=10):
    old=None
    for _ in range(it):
        l=assign(Z,S,C,w,mode)
        if old is not None and (l==old).all(): break
        old=l; C=update(Z,S,l,C,w,mode)
    return l,C
if __name__=="__main__":
    ds=sys.argv[1]; r=np.random.default_rng(0); T=364; N=["widen","slant","dates"]
    if ds=="synth":
        t=np.arange(T); y=np.repeat(np.arange(4),40); print("synthetic: 4 groups (weekly peak early/late x yearly peak in month 9 or 11), daily, ARI with the true groups")
        for w in (3,7):
            for f in (0,.25,.5,.75):
                R=[]
                for s in range(4):
                    r=np.random.default_rng(s); X=r.normal(0,.5,(160,T))
                    for i,c in enumerate(y): X[i]+=1.5*((t%7)==(1 if c%2 else 5))+1.5*np.exp(-((t-(270 if c<2 else 330)-r.integers(-3,4))/15)**2)
                    S=r.integers(0,int(f*T)+1,160); Z=norm(X,S); F=norm(X,S*0); C0=KMeans(4,n_init=10,random_state=s).fit(F).cluster_centers_
                    R.append([ari(y,fit(Z,S,C0,w,q)[0]) for q in range(3)])
                print(f"  w={w} up to {f:.0%} missing at the start:"," ".join(f"{a} {v:.2f}" for a,v in zip(N,np.mean(R,0))),flush=True)
        sys.exit()
    import pandas as pd
    from skforecast.datasets import fetch_dataset
    if ds=="m4": d=fetch_dataset("m4_hourly",verbose=False); X=np.array([g["value"].to_numpy(float)[-T:] for _,g in d.groupby("series_id")])
    elif ds=="bdg": W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)].iloc[-T:]; X=W.loc[:,W.std()>1e-6].to_numpy(float).T.copy()
    else: W=pd.read_pickle("m5.pkl").iloc[-T:]; X=W.loc[:,W.std()>1e-6].to_numpy(float).T.copy()
    X=X[r.permutation(len(X))[:200]]; n=len(X); S0=np.zeros(n,np.int64); F=norm(X,S0)
    for w in (3,7):
        C0=KMeans(6,n_init=10,random_state=0).fit(F).cluster_centers_; ref,C=fit(F,S0,C0,w,2)
        for f in (.1,.25,.5,.75):
            S=r.integers(0,int(f*T)+1,n); Z=norm(X,S)
            print(f"{ds} n={n} w={w} up to {f:.0%} missing at the start | same cluster, fixed centroids:"," ".join(f"{a} {100*(assign(Z,S,C,w,q)==ref).mean():.0f}%" for q,a in enumerate(N)),"| ARI, full fit:"," ".join(f"{a} {ari(ref,fit(Z,S,C0,w,q)[0]):.2f}" for q,a in enumerate(N)),flush=True)
