import sys,time,numpy as np,pandas as pd
from feats3 import *
from skforecast.datasets import fetch_dataset
if sys.argv[1]=="time":
    r=np.random.default_rng(0); X=5+np.sin(np.arange(1000)*2*np.pi/7)+r.normal(0,1,(2500,1000)); X[r.random(X.shape)<.1]=np.nan; X[r.random(X.shape)<.1]=0
    t=time.time(); f,S,Z=funcs(X,7); print("shared (z-score, decomposition, profile) %.2f s"%(time.time()-t))
    o=[]
    for k,g in f.items(): t=time.time(); g(); o.append((time.time()-t,k))
    print("2,500 series x 1,000 obs:"," ".join(f"{k} {v:.2f}" for v,k in sorted(o)[::-1]),"| total %.2f"%sum(v for v,_ in o)); sys.exit()
d=fetch_dataset("m4_hourly",verbose=False); m4=np.array([g["value"].to_numpy(float)[-600:] for _,g in d.groupby("series_id")])
W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)].iloc[-600:]; W=W.loc[:,W.notna().all()&(W.std()>1e-6)]; bdg=W.to_numpy(float).T.copy()
W=pd.read_pickle("m5.pkl").iloc[-600:]; m5=W.loc[:,W.std()>1e-6].to_numpy(float).T.copy()
C=[]
for n,X,m in (("m4",m4,24),("bdg",bdg,7),("m5",m5,7)): C.append(pd.DataFrame(table(X,m)[0]).corr("spearman")); print(n,X.shape,end=" ")
print()
M=np.array([c.to_numpy() for c in C]); N=C[0].columns; P=[]
for i in range(len(N)):
    for j in range(i): P.append((np.nanmin(np.abs(M[:,i,j])),np.nanmean(np.abs(M[:,i,j])),N[i],N[j],M[:,i,j].round(2)))
print("pairs by mean |Spearman| (m4,bdg,m5)")
for q in sorted(P,key=lambda q:-q[1])[:26]: print(f"{q[1]:.2f} {q[2]:16s} {q[3]:16s} {q[4]}")
