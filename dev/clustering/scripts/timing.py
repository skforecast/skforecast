import time,numpy as np,pandas as pd,dtw,numba
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage,fcluster
print("threads",numba.get_num_threads())
X=pd.read_pickle("bdg_raw.pkl"); X=X.loc[:,(X==0).mean()<.3].iloc[-365:]
sd=X.std(); X=X.loc[:,sd>1e-6]; X=((X-X.mean())/X.std()).T.to_numpy().copy(); print(X.shape)
dtw.pairwise(X[:8,:40],3); dtw.kdba(X[:40,:40],3,3,2)
t=time.time(); D=dtw.pairwise(X[:600],18); a=time.time()-t
npair=600*599/2; T=X.shape[1]
print(f"pairwise n=600 T={T} w=18 (5%): {a:.1f}s -> {a/npair*1e6:.0f} us/pair(4 thr); extrap N=1000 {a*(1000/600)**2:.0f}s 3000 {a*25:.0f}s 10000 {a*(1e4/600)**2/60:.0f}min")
t=time.time(); dtw.pairwise(X[:300],36); b=time.time()-t; print(f"w=36 (10%) n=300 {b:.1f}s extrap 3000 {b*100:.0f}s")
t=time.time(); dtw.pairwise(X[:120],365); b=time.time()-t; print(f"no window n=120 {b:.1f}s extrap 3000 {b*625:.0f}s")
Xb=np.vstack([X]*3)[:3000]; Xb=Xb+np.random.default_rng(0).normal(0,.1,Xb.shape)
t=time.time(); KMeans(8,n_init=10,random_state=0).fit(Xb); print(f"euclid kmeans n=3000 n_init=10 {time.time()-t:.2f}s")
for lb in (0,1,2):
    t=time.time(); l,C,p,it=dtw.kdba(Xb,8,18,10,0,lb); print(f"kdba n=3000 k=8 w=5% lb={lb} {time.time()-t:.1f}s iters={it} pruned={np.round(p,2)}")
t=time.time(); Z=linkage(D[np.triu_indices(600,1)],"average"); print("linkage",round(time.time()-t,2))
for m in ("average","complete","ward"):
    Z=linkage(D[np.triu_indices(600,1)],m); print(m,[np.sort(np.bincount(fcluster(Z,k,"maxclust")))[::-1][:k].tolist() for k in (4,8)])
