"""One model per cluster versus a global one: features, Chronos-3 embeddings and both. python emb_fc.py <m4, bdg or m5> <seed>"""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from feats2 import std
from feats3 import table
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold,backtesting_forecaster_multiseries
from skforecast.preprocessing import RollingFeatures
ds,seed=sys.argv[1],sys.argv[2]; m,h,nf=(24,24,3) if ds=="m4" else (7,14,4); K=6
W=pd.read_pickle(f"emb_{ds}{seed}.pkl"); e=np.load("emb_chronos-3-small.npz"); k=ds+seed
ntr=len(W)-h*nf; tr=W.iloc[:ntr]; scale=(tr-tr.shift(m)).abs().mean().clip(lower=1e-2 if ds=="m5" else 1e-6)
def ev(cols):
    f=ForecasterRecursiveMultiSeries(LGBMRegressor(n_estimators=200,learning_rate=.05,verbose=-1,n_jobs=1,random_state=1),lags=list(range(1,m+1))+[2*m],window_features=RollingFeatures(["mean","std"],window_sizes=2*m),encoding="ordinal",transformer_series=StandardScaler())
    met,_=backtesting_forecaster_multiseries(f,W[cols],TimeSeriesFold(steps=h,initial_train_size=ntr,refit=False),metric="mean_absolute_error",n_jobs=1,show_progress=False,suppress_warnings=True)
    return met.set_index("levels")["mean_absolute_error"].reindex(cols)/scale[cols]
part=lambda l: pd.concat([ev(list(W.columns[l==c])) for c in np.unique(l)]).mean()
g=ev(list(W.columns)).mean()
P,S=table(tr.to_numpy().T.copy(),m); N=["trend_strength","seasonal_strength","linearity","curvature","acf_1","acf_diff1","entropy","cv2_nonzero","zeros","spikiness"]
S=std(S); S=S*min(1,np.sqrt(len(N)/S.shape[1])); F=np.c_[S,std(np.column_stack([P[n] for n in N]))]; M=std(e[k+"_mean"]); R=std(e[k+"_reg"]); pc=PCA(10,random_state=0).fit_transform(M)
for n,X in {"features":F,"emb mean":M,"emb REG":R,"features+emb":np.c_[F,M],"features+PCA10":np.c_[F,std(pc)]}.items():
    L=[KMeans(K,n_init=10,random_state=s).fit_predict(X) for s in range(3)]; G=[100*(part(l)/g-1) for l in L]
    print(f"{k} {n:15s} {np.mean(G):+6.1f} ({min(G):+.1f},{max(G):+.1f}) largest {np.mean([np.bincount(l).max()/len(l) for l in L]):.0%}",flush=True)
