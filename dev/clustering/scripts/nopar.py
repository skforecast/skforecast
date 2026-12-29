import time
s=open("dtw.py").read().replace("cache=True,parallel=True","").replace("cache=True","").replace("prange(","range(").replace("njit, range","njit").replace("import njit, prange","import njit")
t=time.time(); import numba; ns={}; exec(s,ns); import numpy as np
X=np.random.default_rng(0).normal(size=(4,50)); t=time.time(); ns["pairwise"](X,5); print("sequential, cold 1st pairwise",round(time.time()-t,2))
t=time.time(); ns["kdba"](np.random.normal(size=(40,50)),3,5,2); print("sequential cold kdba",round(time.time()-t,2))
