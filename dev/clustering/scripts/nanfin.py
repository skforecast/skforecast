"""Final list of features: ARI between the groups with complete data and with missing data."""
import sys,numpy as np,pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
from feats2 import std
from feats3 import table
ONLY=sys.argv[1]
from sklearn.cluster import KMeans
from skforecast.datasets import fetch_dataset
DEF=["trend_strength","seasonal_strength","linearity","curvature","entropy","acf_1","acf_diff1","spikiness","cv2_nonzero","zeros"]
interp=lambda X:pd.DataFrame(X.T).interpolate(limit_direction="both").to_numpy().T
def fit(X,m,s=0):
    P,S=table(X,m); return KMeans(6,n_init=10,random_state=s).fit_predict(np.c_[std(S),std(np.column_stack([P[k] for k in DEF]))])
d=fetch_dataset("m4_hourly",verbose=False); m4=np.array([g["value"].to_numpy(float)[-600:] for _,g in d.groupby("series_id")])
W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)].iloc[-600:]; W=W.loc[:,W.notna().all()&(W.std()>1e-6)]; bdg=W.to_numpy(float).T.copy()
W=pd.read_pickle("m5.pkl").iloc[-600:]; m5=W.loc[:,W.std()>1e-6].to_numpy(float).T.copy()
for nm,X,m in (("m4",m4,24),("bdg",bdg,7),("m5",m5,7)):
    if nm!=ONLY: continue
    r=np.random.default_rng(1); n,T=X.shape; l0=fit(X,m); print(nm,X.shape,"another seed %.2f"%ari(l0,fit(X,m,1)),flush=True)
    a=np.where(r.random(X.shape)<.2,np.nan,X); b=X.copy(); c=X.copy(); e=X.copy()
    for i in range(n): q=r.integers(0,T-180); b[i,q:q+180]=np.nan; c[i,:r.integers(0,T//2)]=np.nan; e[i,:r.integers(0,T//4)]=np.nan
    for k,Y in (("20% random",a),("gap 180",b),("late start 0-25%",e),("late start 0-50%",c)): print(f"  {k:17s} ignoring {ari(l0,fit(Y,m)):.2f} interpolating {ari(l0,fit(interp(Y),m)):.2f}",flush=True)
    print("  control, last 75% of the data, complete: {:.2f}; last 50%: {:.2f}".format(ari(l0,fit(X[:,T//4:],m)),ari(l0,fit(X[:,T//2:],m))))
