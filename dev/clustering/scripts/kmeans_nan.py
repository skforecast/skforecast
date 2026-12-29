"""k-means ignoring NaN: numpy and numba against scikit-learn. Same initial centroids, one initialization."""
import warnings; warnings.filterwarnings("ignore")
import sys,time,platform
import numpy as np,sklearn,numba,scipy
from numba import njit,prange
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
K,T,IT=8,1000,100

def km_numpy(Z,C,max_iter=IT):
    ok=np.isfinite(Z); full=ok.all(); V=Z if full else np.where(ok,Z,0.); M=None if full else ok.astype(Z.dtype)
    x2=(V**2).sum(1)[:,None]; C=C.copy(); old=None; n=len(V); k=len(C)
    for it in range(1,max_iter+1):
        D=x2-2*(V@C.T)+((C**2).sum(1) if full else M@(C**2).T)
        l=D.argmin(1)
        if old is not None and (l==old).all(): break
        old=l; H=np.zeros((k,n),Z.dtype); H[l,np.arange(n)]=1
        num=H@V; den=H.sum(1)[:,None] if full else H@M
        C=np.where(den>0,num/np.maximum(den,1),C if full else 0.)
    return l,C,it

FM={"reassoc","nsz","contract","arcp"}
@njit(parallel=True,fastmath=FM)
def nb_assign(V,M,C,l):
    for i in prange(V.shape[0]):
        b=np.inf
        for c in range(C.shape[0]):
            s=0.
            for t in range(V.shape[1]):
                d=V[i,t]-C[c,t]; s+=M[i,t]*d*d
            if s<b: b=s; l[i]=c
@njit(parallel=True,fastmath=FM)
def nb_update(V,M,C,l):
    for c in prange(C.shape[0]):
        num=np.zeros(C.shape[1]); den=np.zeros(C.shape[1])
        for i in range(V.shape[0]):
            if l[i]==c:
                for t in range(V.shape[1]): num[t]+=V[i,t]; den[t]+=M[i,t]
        for t in range(C.shape[1]): C[c,t]=num[t]/den[t] if den[t]>0 else 0.
def km_numba(Z,C,max_iter=IT):
    ok=np.isfinite(Z); V=np.where(ok,Z,0.); M=ok.astype(Z.dtype); C=C.copy(); l=np.zeros(len(V),np.int64); old=None
    for it in range(1,max_iter+1):
        nb_assign(V,M,C,l)
        if old is not None and (l==old).all(): break
        old=l.copy(); nb_update(V,M,C,l)
    return l,C,it
def km_sk(Z,C,max_iter=IT):
    m=KMeans(K,init=C,n_init=1,max_iter=max_iter,tol=0).fit(Z); return m.labels_,m.cluster_centers_,m.n_iter_

def data(n,seed=0):
    r=np.random.default_rng(seed); t=np.arange(T); g=r.integers(0,K,n)
    P=np.array([np.sin(2*np.pi*t/365+a)*b for a,b in zip(r.uniform(0,6,K),r.uniform(.3,1,K))])+r.normal(0,.5,(K,7))[:,t%7]
    X=P[g]*r.uniform(.3,1.2,(n,1))+np.cumsum(r.normal(0,.05,(n,T)),1)+r.normal(0,.8,(n,T))
    return X,r
zn=lambda X:(X-np.nanmean(X,1,keepdims=True))/np.nanstd(X,1,keepdims=True)
def med(f,*a,rep=5):
    ts=[]
    for _ in range(rep): t=time.perf_counter(); o=f(*a); ts.append(time.perf_counter()-t)
    return np.median(ts),min(ts),max(ts),o
print("python",platform.python_version(),"numpy",np.__version__,"sklearn",sklearn.__version__,"numba",numba.__version__,"threads",numba.get_num_threads())
X,r=data(20); Z=zn(X); t=time.perf_counter(); km_numba(Z,Z[:K].copy()); print("numba first call %.1f s"%(time.perf_counter()-t))
for n in (500,3000,10000):
    X,r=data(n); Z=zn(X); C=Z[r.choice(n,K,replace=False)].copy()
    ref=None
    for nm,f in (("sklearn",km_sk),("numpy",km_numpy),("numba",km_numba)):
        m,a,b,(l,c,it)=med(f,Z,C); ref=(l,c) if ref is None else ref
        print(f"n={n:5d} complete {nm:8s} {m:.3f} s ({a:.3f}-{b:.3f}) it={it} ARI vs sklearn={ari(ref[0],l):.4f} max centroid diff={np.abs(ref[1]-c).max():.1e}",flush=True)
    Y=X.copy(); full=ref[0]
    for i in range(n): Y[i,:r.integers(0,T//2)]=np.nan          # late starts
    Y[r.random(Y.shape)<.05]=np.nan
    Zy=zn(Y); Cy=np.where(np.isfinite(Zy),Zy,0)[r.choice(n,K,replace=False)].copy(); ref=None
    for nm,f in (("numpy",km_numpy),("numba",km_numba)):
        m,a,b,(l,c,it)=med(f,Zy,Cy); ref=(l,c) if ref is None else ref
        print(f"n={n:5d} NaN {np.isnan(Y).mean():.0%}  {nm:8s} {m:.3f} s ({a:.3f}-{b:.3f}) it={it} ARI vs numpy={ari(ref[0],l):.4f} max centroid diff={np.abs(ref[1]-c).max():.1e}",flush=True)
