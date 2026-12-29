"""k-DBA: how long a gap can be interpolated. Centroids are fixed (complete data); only the series with gaps changes."""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd,dtw
from feats import zs
from skforecast.datasets import fetch_dataset
ds=sys.argv[1]; r=np.random.default_rng(0); T=364
if ds=="m4": d=fetch_dataset("m4_hourly",verbose=False); X=np.array([g["value"].to_numpy(float)[-T:] for _,g in d.groupby("series_id")]); m=24
elif ds=="bdg": W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)].iloc[-T:]; W=W.loc[:,W.notna().all()&(W.std()>1e-6)]; X=W.to_numpy(float).T.copy(); m=7
else: W=pd.read_pickle("m5.pkl").iloc[-T:]; W=W.loc[:,W.std()>1e-6]; X=W.to_numpy(float).T.copy(); m=7
X=X[r.permutation(len(X))[:400]]; n=len(X); Z=zs(X); interp=lambda A:pd.DataFrame(A.T).interpolate(limit_direction="both").to_numpy().T
def gaps(L,share):                       # share=0: one gap; otherwise non-overlapping gaps up to that share
    Y=X.copy(); q=1 if share==0 else max(1,round(share*T/L)); slots=(T-2)//(L+1)
    for i in range(n):
        o=r.integers(0,T-2-slots*(L+1)+1); s=r.choice(slots,min(q,slots),replace=False)
        for a in 1+o+s*(L+1): Y[i,a:a+L]=np.nan
    return zs(interp(Y))
LS=[1,2,3,5,7,10,14,18,24,36,48,72]
for wp in (3,18):
    C=min((dtw.kdba(Z,6,wp,10,s) for s in range(3)),key=lambda o:dtw.assign(Z,o[1],wp,1)[1].sum())[1]; l0,d0,_=dtw.assign(Z,C,wp,0); top=np.bincount(l0).max()/n
    print(f"{ds} n={n} period={m} window={wp} largest cluster {top:.0%}: % of series that keep their cluster")
    for sh in (0,.1,.25): print(f"   {'one gap   ' if sh==0 else f'{sh:.0%} missing'}"," ".join(f"L{L}:{100*np.mean([(dtw.assign(gaps(L,sh),C,wp,0)[0]==l0).mean() for _ in range(3)]):.0f}" for L in LS),flush=True)
