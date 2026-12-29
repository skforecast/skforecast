"""k-DBA: effect of the window. python window.py synth | time | <m4, bdg or m5> <seed>"""
import sys,time,warnings; warnings.filterwarnings("ignore")
import numpy as np,dtw
from feats import zs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
mode=sys.argv[1]; WS=[1,3,7,14,28,None]
def best(Z,k,w,seeds=3): return min((dtw.kdba(Z,k,w,10,q) for q in range(seeds)),key=lambda o:dtw.assign(Z,o[1],w,1)[1].sum())[0]
if mode=="synth":
    T=182; t=np.arange(T); y=np.repeat([0,1,2],40)
    def cal(r):
        X=r.normal(0,.4,(120,T))
        for i,c in enumerate(y): X[i,(t%7)==4+c]+=2
        return X
    def shift(J):
        def g(r):
            X=r.normal(0,.15,(120,T))
            for i,c in enumerate(y):
                u=t-91-r.integers(-J,J+1); X[i]+=[np.exp(-u**2/50),np.exp(-(u-9)**2/18)+np.exp(-(u+9)**2/18),(np.abs(u)<9)*1.][c]*2
            return X
        return g
    for n,g in (("weekly peak Fri/Sat/Sun",cal),("event shifted +-3",shift(3)),("event shifted +-9",shift(9)),("event shifted +-20",shift(20))):
        R=[]
        for s in range(5):
            Z=zs(g(np.random.default_rng(s))); R.append([ari(y,KMeans(3,n_init=10,random_state=s).fit_predict(Z))]+[ari(y,best(Z,3,w or T)) for w in WS])
        print(f"{n:26s} euclid {np.mean(R,0)[0]:.2f} |"," ".join(f"w{w}:{v:.2f}" for w,v in zip(WS,np.mean(R,0)[1:])),flush=True)
elif mode=="time":
    import pandas as pd
    W=pd.read_pickle("m5.pkl").iloc[-364:]; Z=zs(W.loc[:,W.std()>1e-6].to_numpy(float).T.copy())[:1000]; dtw.kdba(Z[:20],2,3,2,0)
    for w in WS:
        o=[]
        for _ in range(3):
            t0=time.perf_counter(); r=dtw.kdba(Z,6,w or 364,10,0); o.append(time.perf_counter()-t0)
        print(f"n={len(Z)} T=364 w={w}: {np.median(o):.2f}s, {r[3]} iterations",flush=True)
else:
    import pandas as pd
    from lightgbm import LGBMRegressor
    from sklearn.preprocessing import StandardScaler
    from skforecast.recursive import ForecasterRecursiveMultiSeries
    from skforecast.model_selection import TimeSeriesFold,backtesting_forecaster_multiseries
    from skforecast.preprocessing import RollingFeatures
    from skforecast.datasets import fetch_dataset
    ds,seed=mode,int(sys.argv[2]); r=np.random.default_rng(seed); K=6; m,h,nf=7,14,4
    if ds=="bdg": W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)&(W.iloc[:-56].std()>1e-6)].iloc[-600:]
    elif ds=="m5": W=pd.read_pickle("m5.pkl").iloc[-600:]; W=W.loc[:,W.iloc[:-56].std()>1e-6]
    else:
        d=fetch_dataset("m4_hourly",verbose=False); W=pd.DataFrame({k:g["value"].to_numpy()[-700:] for k,g in d.groupby("series_id")}); W.index=pd.date_range("2020-01-06",periods=700,freq="h"); m,h,nf=24,24,3
    W=W.astype(float); W=W[r.choice(W.columns,min(200,W.shape[1]),replace=False)]
    ntr=len(W)-h*nf; tr=W.iloc[:ntr]; scale=(tr-tr.shift(m)).abs().mean().clip(lower=1e-2 if ds=="m5" else 1e-6)
    Z=zs(tr.to_numpy().T.copy()[:,-364:])
    def ev(cols):
        f=ForecasterRecursiveMultiSeries(LGBMRegressor(n_estimators=200,learning_rate=.05,verbose=-1,n_jobs=1,random_state=1),lags=list(range(1,m+1))+[2*m],window_features=RollingFeatures(["mean","std"],window_sizes=2*m),encoding="ordinal",transformer_series=StandardScaler())
        met,_=backtesting_forecaster_multiseries(f,W[cols],TimeSeriesFold(steps=h,initial_train_size=ntr,refit=False),metric="mean_absolute_error",n_jobs=1,show_progress=False,suppress_warnings=True)
        return met.set_index("levels")["mean_absolute_error"].reindex(cols)/scale[cols]
    part=lambda l: pd.concat([ev(list(W.columns[l==c])) for c in np.unique(l)]).mean()
    g=ev(list(W.columns)).mean(); out=[f"{ds}{seed} global {g:.3f}"]
    for w in [0]+WS:
        L=[KMeans(K,n_init=10,random_state=s).fit_predict(Z) if w==0 else dtw.kdba(Z,K,w or 364,10,s)[0] for s in range(3)]
        G=[100*(part(l)/g-1) for l in L]; print(f"{ds}{seed} {'euclid' if w==0 else 'w'+str(w):7s} {np.mean(G):+6.1f} ({min(G):+.1f},{max(G):+.1f}) largest {np.mean([np.bincount(l).max()/len(l) for l in L]):.0%}",flush=True)
