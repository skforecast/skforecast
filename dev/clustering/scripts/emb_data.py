"""Saves the training samples used by emb_fc.py and two synthetic sets with known groups, without the class label."""
import numpy as np,pandas as pd
from skforecast.datasets import fetch_dataset
out={}
for ds in ("m4","bdg","m5"):
    m,h,nf=7,14,4
    if ds=="bdg": B=pd.read_pickle("bdg_raw.pkl"); B=B.loc[:,((B==0).mean()<.3)&(B.iloc[:-56].std()>1e-6)].iloc[-600:]
    elif ds=="m5": B=pd.read_pickle("m5.pkl").iloc[-600:]; B=B.loc[:,B.iloc[:-56].std()>1e-6]
    else:
        d=fetch_dataset("m4_hourly",verbose=False); B=pd.DataFrame({k:g["value"].to_numpy()[-700:] for k,g in d.groupby("series_id")}); B.index=pd.date_range("2020-01-06",periods=700,freq="h"); m,h,nf=24,24,3
    for seed in (0,1):
        r=np.random.default_rng(seed); W=B.astype(float); W=W[r.choice(W.columns,min(200,W.shape[1]),replace=False)]
        W.to_pickle(f"emb_{ds}{seed}.pkl"); out[f"{ds}{seed}"]=W.iloc[:len(W)-h*nf].to_numpy().T
T=364; t=np.arange(T); y=np.repeat([0,1,2],40); r=np.random.default_rng(0)
A=r.normal(0,.4,(120,T)); E=r.normal(0,.3,(120,T))
for i,c in enumerate(y): A[i,(t%7)==4+c]+=2; E[i]+=[np.zeros(T),1.5*np.sin(2*np.pi*(t+r.integers(7))/7),3*t/T][c]
out["syn_weekday"]=A*r.uniform(1,100,(120,1)); out["syn_behaviour"]=E*r.uniform(1,100,(120,1))
np.savez("emb_in.npz",**out)
