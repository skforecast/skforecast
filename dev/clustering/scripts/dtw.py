import numpy as np
from numba import njit, prange
@njit(cache=True)
def dtw_sq(a,b,w,best):
    n=len(a); m=len(b); INF=np.inf
    w=max(w,abs(n-m))
    prev=np.full(m+1,INF); cur=np.full(m+1,INF); prev[0]=0.
    for i in range(1,n+1):
        lo=max(1,i-w); hi=min(m,i+w)
        cur[lo-1]=INF; mn=INF
        for j in range(lo,hi+1):
            d=a[i-1]-b[j-1]; d*=d
            p=prev[j-1]
            if prev[j]<p: p=prev[j]
            if cur[j-1]<p: p=cur[j-1]
            cur[j]=d+p
            if cur[j]<mn: mn=cur[j]
        if hi<m: cur[hi+1]=INF
        if mn>=best: return INF
        prev,cur=cur,prev
    return prev[m]
@njit(cache=True,parallel=True)
def pairwise(X,w):
    n=X.shape[0]; D=np.zeros((n,n))
    for k in prange(n):
        i = k//2 if k%2==0 else n-1-k//2   # balance triangular load
        for j in range(i+1,n):
            v=np.sqrt(dtw_sq(X[i],X[j],w,np.inf)); D[i,j]=v; D[j,i]=v
    return D
@njit(cache=True)
def envelope(c,w):
    n=len(c); U=np.empty(n); L=np.empty(n)
    for i in range(n):
        s=c[max(0,i-w):min(n,i+w+1)]; U[i]=s.max(); L[i]=s.min()
    return L,U
@njit(cache=True)
def lbk(x,L,U,best):
    s=0.
    for i in range(len(x)):
        if x[i]>U[i]: s+=(x[i]-U[i])**2
        elif x[i]<L[i]: s+=(x[i]-L[i])**2
        if s>=best: return np.inf
    return s
@njit(cache=True,parallel=True)
def assign(X,C,w,use_lb):
    n=X.shape[0]; k=C.shape[0]; lab=np.empty(n,np.int64); dist=np.empty(n); pr=np.zeros(n)
    Ls=np.empty_like(C); Us=np.empty_like(C)
    for c in range(k): Ls[c],Us[c]=envelope(C[c],w)
    for i in prange(n):
        best=np.inf; bi=0
        for c in range(k):
            if use_lb==1 and lbk(X[i],Ls[c],Us[c],best)>=best:
                pr[i]+=1; continue
            d=dtw_sq(X[i],C[c],w,best if use_lb>=1 else np.inf)
            if d<best: best=d; bi=c
        lab[i]=bi; dist[i]=best
    return lab,dist,pr.sum()/(n*k)
@njit(cache=True)
def dba_acc(x,c,w,num,den):
    n=len(x); m=len(c); D=np.full((n+1,m+1),np.inf); D[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-w),min(m,i+w)+1):
            D[i,j]=(x[i-1]-c[j-1])**2+min(D[i-1,j-1],D[i-1,j],D[i,j-1])
    i=n;j=m
    while i>0 and j>0:
        num[j-1]+=x[i-1]; den[j-1]+=1
        a=D[i-1,j-1];b=D[i-1,j];e=D[i,j-1]
        if a<=b and a<=e: i-=1;j-=1
        elif b<=e: i-=1
        else: j-=1
@njit(cache=True,parallel=True)
def dba(X,lab,C,w):
    out=C.copy()
    for c in prange(C.shape[0]):
        num=np.zeros(C.shape[1]);den=np.zeros(C.shape[1])
        for i in range(X.shape[0]):
            if lab[i]==c: dba_acc(X[i],C[c],w,num,den)
        if den.min()>0: out[c]=num/den
    return out
def kdba(X,k,w,iters=10,seed=0,use_lb=1):
    from sklearn.cluster import KMeans
    C=KMeans(k,n_init=1,random_state=seed).fit(X).cluster_centers_.copy(); prs=[];old=None
    for it in range(iters):
        lab,dist,p=assign(X,C,w,use_lb); prs.append(p)
        if old is not None and (lab==old).all(): break
        old=lab; C=dba(X,lab,C,w)
    return lab,C,prs,it+1
