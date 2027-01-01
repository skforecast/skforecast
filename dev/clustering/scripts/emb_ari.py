import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from feats3 import table
from feats2 import std
d=np.load("emb_in.npz"); e=np.load("emb_chronos-3-small.npz"); y=np.repeat([0,1,2],40); N=["trend_strength","seasonal_strength","linearity","curvature","acf_1","acf_diff1","entropy","cv2_nonzero","zeros","spikiness"]
km=lambda M:np.mean([ari(y,KMeans(3,n_init=10,random_state=s).fit_predict(M)) for s in range(5)])
for k in ("syn_weekday","syn_behaviour"):
    P,S=table(d[k].copy(),7); F=np.c_[std(S),std(np.column_stack([P[n] for n in N]))]
    print(k,"ARI | skforecast features %.2f | embedding mean %.2f | REG %.2f | both %.2f"%(km(F),km(std(e[k+"_mean"])),km(std(e[k+"_reg"])),km(np.c_[F,std(e[k+"_mean"])])))
