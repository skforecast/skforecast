import numpy as np,pandas as pd
from scipy.stats import spearmanr
from feats3 import table
from skforecast.datasets import fetch_dataset
d=fetch_dataset("m4_hourly",verbose=False); m4=np.array([g["value"].to_numpy(float)[-600:] for _,g in d.groupby("series_id")])
W=pd.read_pickle("bdg_raw.pkl"); W=W.loc[:,((W==0).mean()<.3)].iloc[-600:]; W=W.loc[:,W.notna().all()&(W.std()>1e-6)]; bdg=W.to_numpy(float).T[:600].copy()
r=np.random.default_rng(0); R={}
for n,X,m in (("m4",m4,24),("bdg",bdg,7)):
    F=table(X,m)[0]; a=np.where(r.random(X.shape)<.2,np.nan,X); b=X.copy()
    for i in range(len(b)): b[i,:r.integers(0,300)]=np.nan
    for nm,Y in (("20%",a),("late",b)):
        G=table(Y,m)[0]; R[f"{n} {nm}"]={k:spearmanr(F[k],G[k])[0] for k in F}
print("Spearman between complete data and data with NaN"); print(pd.DataFrame(R).round(2).to_string())
