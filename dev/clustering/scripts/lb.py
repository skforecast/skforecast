import numpy as np,pandas as pd,dtw,time
from feats import *
for n in ("bdg_raw","store"):
    X=pd.read_pickle(n+".pkl"); X=X.loc[:,((X==0).mean()<.3)&(X.iloc[-364:].std()>1e-6)].iloc[-364:].to_numpy().T.copy(); Z=zs(X)
    for k in (8,30):
        for w in (18,36):
            print(n,len(Z),"k",k,"w",w,"LB pruned",np.round(np.mean(dtw.kdba(Z,k,w,5,0,1)[2]),2))
t=time.time(); F=feats(np.tile(X,(20,1))+1,7); a=time.time()-t; from sklearn.cluster import KMeans
t=time.time(); KMeans(8,n_init=10,random_state=0).fit(F); print("10000 series: features",round(a,2),"s kmeans",round(time.time()-t,2),"s")
