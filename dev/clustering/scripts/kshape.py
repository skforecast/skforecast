import numpy as np
from feats import zs
def sbd_all(FZ,c,n,nf):
    # Z rows and c are z-normalised: norm = sqrt(T)
    cc=np.fft.irfft(FZ*np.conj(np.fft.rfft(c,nf)),nf); cc=np.concatenate([cc[:,-(n-1):],cc[:,:n]],1)/(np.sqrt(n)*np.linalg.norm(c)+1e-12)
    j=cc.argmax(1); return 1-cc[np.arange(len(cc)),j], j-(n-1)
def extract(X,shifts):
    n=X.shape[1]; A=np.zeros_like(X)
    for i,s in enumerate(shifts):
        s=-s
        if s>=0: A[i,s:]=X[i,:n-s]
        else: A[i,:n+s]=X[i,-s:]
    A=zs(A); S=A-A.mean(1,keepdims=True)
    _,_,V=np.linalg.svd(S,full_matrices=False); c=V[0]
    if ((A-c)**2).sum()>((A+c)**2).sum(): c=-c
    return zs(c[None])[0]
def kshape(Z,k,iters=30,n_init=3,seed=0):
    N,n=Z.shape; nf=2**int(np.ceil(np.log2(2*n-1))); FZ=np.fft.rfft(Z,nf); best=(np.inf,None)
    for q in range(n_init):
        r=np.random.default_rng(seed+q); lab=r.integers(0,k,N); C=np.zeros((k,n)); 
        for it in range(iters):
            for c in range(k):
                m=np.where(lab==c)[0]
                if len(m)==0: C[c]=Z[r.integers(N)]; continue
                sh=sbd_all(FZ[m],C[c],n,nf)[1] if C[c].any() else np.zeros(len(m),int)
                C[c]=extract(Z[m],sh)
            D=np.stack([sbd_all(FZ,C[c],n,nf)[0] for c in range(k)],1); new=D.argmin(1)
            if (new==lab).all(): break
            lab=new
        o=D.min(1).sum()
        if o<best[0]: best=(o,lab)
    return best[1]
def kmedoids(D,k,n_init=10,seed=0):
    best=(np.inf,None)
    for q in range(n_init):
        r=np.random.default_rng(seed+q); M=r.choice(len(D),k,replace=False)
        for _ in range(50):
            lab=D[:,M].argmin(1); new=np.array([ (lambda m:m[D[np.ix_(m,m)].sum(0).argmin()])(np.where(lab==c)[0]) for c in range(k)])
            if (new==M).all(): break
            M=new
        o=D[np.arange(len(D)),M[lab]].sum()
        if o<best[0]: best=(o,lab)
    return best[1]
