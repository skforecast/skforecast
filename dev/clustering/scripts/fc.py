import sys,warnings;warnings.filterwarnings("ignore")
import numpy as np,pandas as pd,time,numba
numba.set_num_threads(1)
import dtw
from feats import *
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage,fcluster
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold,backtesting_forecaster_multiseries
from skforecast.preprocessing import RollingFeatures
ds,seed=sys.argv[1],int(sys.argv[2]); r=np.random.default_rng(seed); K=6
if ds=="store": W=pd.read_pickle("store.pkl").iloc[-600:]; m,h,nf=7,14,4
elif ds=="bdg":
    W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)&(W.iloc[:-56].std()>1e-6)].iloc[-600:]; m,h,nf=7,14,4
else:
    from skforecast.datasets import fetch_dataset
    d=fetch_dataset("m4_hourly",verbose=False); W=pd.DataFrame({k:g["value"].to_numpy()[-700:] for k,g in d.groupby("series_id")}); W.index=pd.date_range("2020-01-06",periods=700,freq="h"); m,h,nf=24,24,3
W=W.astype(float); W=W[r.choice(W.columns,min(200,W.shape[1]),replace=False)]
ntr=len(W)-h*nf; tr=W.iloc[:ntr]; scale=(tr-tr.shift(m)).abs().mean().clip(lower=1e-6)
X=tr.to_numpy().T.copy(); Z=zs(X); Zd=Z[:,-364:].copy(); w=int(.05*Zd.shape[1])
def model(trees,leaves=31): return ForecasterRecursiveMultiSeries(LGBMRegressor(n_estimators=trees,learning_rate=.05,num_leaves=leaves,verbose=-1,n_jobs=1,random_state=1),lags=list(range(1,m+1))+[2*m],window_features=RollingFeatures(["mean","std"],window_sizes=2*m),encoding="ordinal",transformer_series=StandardScaler())
def ev(cols,trees=200,leaves=31):
    cv=TimeSeriesFold(steps=h,initial_train_size=ntr,refit=False)
    met,_=backtesting_forecaster_multiseries(model(trees,leaves),W[cols],cv,metric="mean_absolute_error",n_jobs=1,show_progress=False,suppress_warnings=True)
    a=met.set_index("levels")["mean_absolute_error"]; return (a.reindex(cols)/scale[cols])
def part(l,**k): return pd.concat([ev(list(W.columns[l==c]),**k) for c in np.unique(l)])
P={}
P["euclid"]=KMeans(K,n_init=10,random_state=0).fit_predict(Z)
P["features"]=KMeans(K,n_init=10,random_state=0).fit_predict(feats(X,m))
P["kdba"]=min((dtw.kdba(Zd,K,w,10,q) for q in range(3)),key=lambda o:dtw.assign(Zd,o[1],w,1)[1].sum())[0]
D=dtw.pairwise(Zd,w); Zl=linkage(D[np.triu_indices(len(D),1)],"average"); P["dtw_avg"]=fcluster(Zl,K,"maxclust")
P["random"]=r.permutation(np.arange(len(D))%K); P["random2"]=r.permutation(np.arange(len(D))%K)
g=ev(list(W.columns)); g3=ev(list(W.columns),trees=600,leaves=63)
print(ds,seed,f"global MASE {g.mean():.3f} | big global {100*(g3.mean()/g.mean()-1):+.1f}% |"," ".join(f"{k} {100*(part(l).mean()/g.mean()-1):+.1f}% {sorted(np.unique(l,return_counts=True)[1].tolist())[::-1]};" for k,l in P.items()),flush=True)
