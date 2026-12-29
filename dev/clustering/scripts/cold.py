import time,numpy as np
t=time.time(); import dtw; print("import",round(time.time()-t,2))
X=np.random.default_rng(0).normal(size=(4,50)); t=time.time(); dtw.pairwise(X,5); print("1st pairwise",round(time.time()-t,2))
t=time.time(); dtw.kdba(np.random.normal(size=(40,50)),3,5,2); print("1st kdba",round(time.time()-t,2))
