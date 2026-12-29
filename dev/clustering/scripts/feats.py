import numpy as np
def zs(X): 
    s=X.std(1,keepdims=True); s[s<1e-8]=1; return (X-X.mean(1,keepdims=True))/s
def feats(X,m=7):
    Z=zs(X); n,T=X.shape; T2=T//m*m; Zc=Z[:,-T2:].reshape(n,-1,m)
    prof=Zc.mean(1); 
    k=np.ones(m)/m; tr=np.array([np.convolve(z,k,"valid") for z in Z])
    Zm=Z[:,m//2:m//2+tr.shape[1]]; det=Zm-tr
    ac=lambda A,l:(A[:,l:]*A[:,:-l]).mean(1)/np.maximum((A**2).mean(1),1e-9)
    t=np.linspace(-1,1,T); slope=(Z*t).mean(1)
    cv=X.std(1)/np.maximum(np.abs(X.mean(1)),1e-9)
    other=np.c_[1-det.var(1),prof.std(1),ac(Z,1),ac(Z,m),ac(np.diff(Z,axis=1),1),slope,np.log1p(cv),(X==0).mean(1),np.abs(Z).max(1)]
    def std(a): s=a.std(0); s[s<1e-9]=1; return np.clip((a-a.mean(0))/s,-4,4)
    return np.c_[prof*1.0, std(other)/np.sqrt(other.shape[1])*1.5]
