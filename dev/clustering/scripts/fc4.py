import sys,time
import numpy as np,pandas as pd
from feats import feats,zs
from feats2 import *
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold,backtesting_forecaster_multiseries
from skforecast.preprocessing import RollingFeatures
from skforecast.datasets import fetch_dataset
ds,seed=sys.argv[1],int(sys.argv[2]); r=np.random.default_rng(seed); K=6
m,h,nf=7,14,4
if ds=="bdg":
    W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)&(W.iloc[:-56].std()>1e-6)].iloc[-600:]
elif ds=="m5":
    W=pd.read_pickle("m5.pkl").iloc[-600:]; W=W.loc[:,W.iloc[:-56].std()>1e-6]
else:
    d=fetch_dataset("m4_hourly",verbose=False); W=pd.DataFrame({k:g["value"].to_numpy()[-700:] for k,g in d.groupby("series_id")}); W.index=pd.date_range("2020-01-06",periods=700,freq="h"); m,h,nf=24,24,3
W=W.astype(float); W=W[r.choice(W.columns,min(200,W.shape[1]),replace=False)]
ntr=len(W)-h*nf; tr=W.iloc[:ntr]; scale=(tr-tr.shift(m)).abs().mean().clip(lower=1e-2 if ds=="m5" else 1e-6)
X=tr.to_numpy().T.copy(); Z=zs(X)
def ev(cols):
    f=ForecasterRecursiveMultiSeries(LGBMRegressor(n_estimators=200,learning_rate=.05,verbose=-1,n_jobs=1,random_state=1),lags=list(range(1,m+1))+[2*m],window_features=RollingFeatures(["mean","std"],window_sizes=2*m),encoding="ordinal",transformer_series=StandardScaler())
    met,_=backtesting_forecaster_multiseries(f,W[cols],TimeSeriesFold(steps=h,initial_train_size=ntr,refit=False),metric="mean_absolute_error",n_jobs=1,show_progress=False,suppress_warnings=True)
    return met.set_index("levels")["mean_absolute_error"].reindex(cols)/scale[cols]
def part(l): return pd.concat([ev(list(W.columns[l==c])) for c in np.unique(l)])
t0=time.time(); g=ev(list(W.columns)).mean(); print(ds,seed,"global MASE %.3f"%g,"%.0fs"%(time.time()-t0),flush=True)
S,F=features(X,m); lev=std(np.log1p(np.abs(X.mean(1)))[:,None])
V={"prototype":feats(X,m)}
for q in ("proto","equal","blocks","scalars","profile"): V[q]=combine(S,F,q)
V["blocks+level"]=np.c_[V["blocks"],lev*.5]
V["euclid"]=Z; V["raw"]=X
for n,A in V.items():
    L=[KMeans(K,n_init=10,random_state=s).fit_predict(A) for s in range(3)]
    G=[100*(part(l).mean()/g-1) for l in L]
    print(f"{ds}{seed} {n:13s} {np.mean(G):+6.1f} ({min(G):+.1f},{max(G):+.1f}) sizes {sorted(np.bincount(L[0]).tolist())[::-1]}",flush=True)
G=[100*(part(r.permutation(np.arange(W.shape[1])%K)).mean()/g-1) for _ in range(3)]; print(f"{ds}{seed} random        {np.mean(G):+6.1f} ({min(G):+.1f},{max(G):+.1f})",flush=True)
