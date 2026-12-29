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
def ev(cols,trees=200,leaves=31,exog=None):
    cv=TimeSeriesFold(steps=h,initial_train_size=ntr,refit=False)
    met,_=backtesting_forecaster_multiseries(model(trees,leaves),W[cols],cv,metric="mean_absolute_error",exog=exog,n_jobs=1,show_progress=False,suppress_warnings=True)
    a=met.set_index("levels")["mean_absolute_error"]; return (a.reindex(cols)/scale[cols])
def part(l,**k): return pd.concat([ev(list(W.columns[l==c]),**k) for c in np.unique(l)])

from sklearn.metrics import silhouette_score
F=feats(X,m); g=ev(list(W.columns))
def rep(n,a):
    a=a.reindex(g.index); assert a.notna().all()
    print(f"{ds}{seed} {n}: mean {100*(a.mean()/g.mean()-1):+.1f}% median {100*(a.median()/g.median()-1):+.1f}% series better {100*(a<g).mean():.0f}%",flush=True)
print(ds,seed,"global mean/median MASE",round(g.mean(),2),round(g.median(),2))
mode=sys.argv[3]
if mode=="k":
    for K in (3,6,12):
        l=KMeans(K,n_init=10,random_state=0).fit_predict(F); rep(f"features k={K} sil={silhouette_score(F,l):.2f}",part(l))
elif mode=="alt":
    l=KMeans(6,n_init=10,random_state=0).fit_predict(F)
    ex={c:pd.DataFrame({"cl":pd.Categorical([l[i]]*len(W),categories=np.unique(l))},index=W.index) for i,c in enumerate(W.columns)}
    rep("global + cluster id as exog",ev(list(W.columns),exog=ex))
    from scipy.cluster.hierarchy import linkage as L
    l=fcluster(L(F,"ward"),6,"maxclust"); rep("ward on features k=6",part(l))
    ex={c:pd.DataFrame(np.repeat(F[[i]],len(W),0),index=W.index,columns=[f"f{j}" for j in range(F.shape[1])]) for i,c in enumerate(W.columns)}
    rep("global + features as static exog",ev(list(W.columns),exog=ex))
else:
    rep("local (one model per series)",part(np.arange(W.shape[1]),trees=100))
