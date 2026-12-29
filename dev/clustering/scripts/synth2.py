import numpy as np,dtw
from feats import *
from kshape import kshape
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
def run(name,gen,k):
    R=[]
    for s in range(5):
        r=np.random.default_rng(s); X,y=gen(r); Z=zs(X); w=int(.05*X.shape[1])
        R.append([ari(y,KMeans(k,n_init=10,random_state=s).fit_predict(Z)),
          max((dtw.kdba(Z,k,w,10,q) for q in range(3)),key=lambda o:-dtw.assign(Z,o[1],w,1)[1].sum())[0] is None or
          ari(y,min((dtw.kdba(Z,k,w,10,q) for q in range(3)),key=lambda o:dtw.assign(Z,o[1],w,1)[1].sum())[0]),
          ari(y,KMeans(k,n_init=10,random_state=s).fit_predict(feats(X)))])
    print(name,"ARI euclid / kDBA 5% / features:",np.round(np.mean(R,0),2))
T=182
def ks(name,gen,k):
    print(name,'ARI kshape',np.round(np.mean([ari(gen(np.random.default_rng(s))[1],kshape(zs(gen(np.random.default_rng(s))[0]),k)) for s in range(5)]),2))
def cal(r):
    y=np.repeat([0,1,2],40); X=r.normal(0,.4,(120,T))
    for i,c in enumerate(y): X[i,(np.arange(T)%7)==4+c]+=2
    return X+5,y
def shift(r):
    y=np.repeat([0,1,2],40); X=r.normal(0,.15,(120,T)); t=np.arange(T)
    for i,c in enumerate(y):
        s=r.integers(-9,10); u=(t-91-s)
        X[i]+= [np.exp(-u**2/50),np.exp(-(u-9)**2/18)+np.exp(-(u+9)**2/18),(np.abs(u)<9)*1.][c]*2
    return X,y
ks("weekly peak",cal,3); ks("shifted event",shift,3)
