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
from feats3 import table
P,S=table(X,m)
A=["trend_strength","seasonal_strength","acf_1","acf_season","acf_diff1","linearity","cv","zeros","max_abs"]
B=["trend_strength","seasonal_strength","linearity","curvature","acf_1","acf_diff1","entropy","cv2_nonzero","zeros"]
L=["trend_strength","seasonal_strength","linearity","curvature","acf_1","entropy","lumpiness","spikiness","crossing_points","flat_spots"]
sel=lambda n:std(np.column_stack([P[k] for k in n]))
V={"current+profile":np.c_[std(S),sel(A)],"new+spikiness+profile":np.c_[std(S),sel(B+["spikiness"])],"new+max_abs+profile":np.c_[std(S),sel(B+["max_abs"])],"all22+profile":np.c_[std(S),sel([k for k in P if k!="adi"])],"literature, no profile":sel(L)}
for n,M in V.items():
    G=[100*(part(KMeans(K,n_init=10,random_state=s).fit_predict(M)).mean()/g-1) for s in range(3)]
    print(f"{ds}{seed} {n:24s} {np.mean(G):+6.1f} ({min(G):+.1f},{max(G):+.1f})",flush=True)
