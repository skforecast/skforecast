"""Weight of the seasonal profile with short and long periods."""
import sys,numpy as np,pandas as pd
from feats2 import std
from feats3 import table
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
DEF=["trend_strength","seasonal_strength","linearity","curvature","entropy","acf_1","acf_diff1","spikiness","cv2_nonzero","zeros"]
def weight(S,F,how):
    p=S.shape[1]; q=(F.std(0)>1e-9).sum()
    if how=="no profile": return F
    if how=="only profile": return std(S)
    if how=="equal": return np.c_[std(S),F]
    if how=="block": return np.c_[std(S)*np.sqrt(q/p),F]
    if how=="block cap": return np.c_[std(S)*np.sqrt(min(1,q/p)),F]
    if how=="common": return np.c_[(S-S.mean(0))*np.sqrt(q/max(S.var(0).sum(),1e-12)),F]
HOW=["no profile","equal","block","block cap","common"]
km=lambda A,s,k=6:KMeans(k,n_init=10,random_state=s).fit_predict(A)
if sys.argv[1]=="synth":
    from scipy.signal import lfilter
    for m,T in ((7,364),(24,480),(52,260),(168,700)):
        out={}
        for sd in range(5):
            r=np.random.default_rng(sd); n=150; t=np.arange(T); y=np.repeat([0,1,2],50)
            wave=lambda s,w:np.exp(-(((t-s+m/2)%m-m/2)**2)/(2*w**2))
            A=np.array([[.0,.012*T/T,0][0]*t for _ in y])                       # case A: same season, different behaviour
            for i,c in enumerate(y):
                e=r.normal(0,1,T); e=lfilter([1],[1,-.8],e) if c==2 else e
                A[i]=20+e+2*np.sin(2*np.pi*(t/m+r.random()))+(c==1)*t*6/T
            B=np.array([20+r.normal(0,1,T)+3*wave(c*m/3,m/12) for c in y])          # case B: only the position of the peak changes
            for nm,X in (("A behaviour",A),("B peak position",B)):
                P,S=table(X,m); F=std(np.column_stack([P[k] for k in DEF]))
                for h in HOW: out.setdefault((nm,h),[]).append(ari(y,km(weight(S,F,h),0,3)))
        print(f"m={m}",{k:round(float(np.mean(v)),2) for k,v in out.items()},flush=True)
    sys.exit()
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold,backtesting_forecaster_multiseries
from skforecast.preprocessing import RollingFeatures
from skforecast.datasets import fetch_dataset
ds,seed=sys.argv[1],int(sys.argv[2]); r=np.random.default_rng(seed)
off=None
if ds in ("m4w","elw"):
    x=pd.read_parquet({"m4w":"hf/m4_weekly.parquet","elw":"hf/monash_electricity_weekly.parquet"}[ds]); T={"m4w":390,"elw":156}[ds]; x=x[x["target"].map(len)>=T]
    W=pd.DataFrame({i:np.asarray(v,float)[-T:] for i,v in enumerate(x["target"])}); W.index=pd.date_range("2015-01-04",periods=T,freq="W")
    wk=np.array([int((pd.Timestamp(s[-T])-pd.Timestamp("1970-01-04")).days//7)%52 for s in x["timestamp"]]); W.columns=[f"{i}" for i in range(W.shape[1])]; off=dict(zip(W.columns,wk)); m,h,nf=52,13,2
    lags=list(range(1,14))+[52]; win=26
elif ds in ("m4h24","m4h168"):
    d=fetch_dataset("m4_hourly",verbose=False); W=pd.DataFrame({k:g["value"].to_numpy(float)[-700:] for k,g in d.groupby("series_id")}); W.index=pd.date_range("2020-01-06",periods=700,freq="h"); m,h,nf=int(ds[3:]),24,3; lags=list(range(1,25))+[48,168]; win=48
else:
    if ds=="bdg": W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)&(W.iloc[:-56].std()>1e-6)].iloc[-600:]
    else: W=pd.read_pickle("m5.pkl").iloc[-600:]; W=W.loc[:,W.iloc[:-56].std()>1e-6]
    m,h,nf=7,14,4; lags=list(range(1,8))+[14]; win=14
W=W[r.choice(W.columns,min(200,W.shape[1]),replace=False)].astype(float); ntr=len(W)-h*nf; tr=W.iloc[:ntr]; W=W.loc[:,tr.std()>1e-6]; tr=tr[W.columns]
scale=(tr-tr.shift(m)).abs().mean().clip(lower=1e-2 if ds=="m5" else 1e-6); X=tr.to_numpy().T.copy()
P,S=table(X,m); F=std(np.column_stack([P[k] for k in DEF]))
if off: S=np.stack([np.roll(s,off[c]) for s,c in zip(S,W.columns)])
def ev(cols):
    f=ForecasterRecursiveMultiSeries(LGBMRegressor(n_estimators=200,learning_rate=.05,verbose=-1,n_jobs=1,random_state=1),lags=lags,window_features=RollingFeatures(["mean","std"],window_sizes=win),encoding="ordinal",transformer_series=StandardScaler())
    q,_=backtesting_forecaster_multiseries(f,W[cols],TimeSeriesFold(steps=h,initial_train_size=ntr,refit=False),metric="mean_absolute_error",n_jobs=1,show_progress=False,suppress_warnings=True)
    return q.set_index("levels")["mean_absolute_error"].reindex(cols)/scale[cols]
part=lambda l:pd.concat([ev(list(W.columns[l==c])) for c in np.unique(l)])
g=ev(list(W.columns)); print(f"{ds}{seed} m={m} n={W.shape[1]}",flush=True)
for hw in ["equal","block cap"]:
    for sd in range(3):
        l=km(weight(S,F,hw),sd); a=part(l).reindex(g.index); d=(a-g).sort_values()
        print(f"{ds}{seed} {hw:10s} mean {100*(a.mean()/g.mean()-1):+6.1f} median {100*(a.median()/g.median()-1):+6.1f} better {100*(a<g).mean():.0f}% | without the 2 worst {100*(a.drop(d.index[-2:]).mean()/g.drop(d.index[-2:]).mean()-1):+6.1f} sizes {sorted(np.bincount(l).tolist())[::-1]}",flush=True)
