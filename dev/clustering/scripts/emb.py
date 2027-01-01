"""Chronos-3 embeddings, one vector per series: mean of the context patches, and the [REG] token. python emb.py <model>"""
import sys,time,warnings; warnings.filterwarnings("ignore")
import numpy as np,torch
from chronos import BaseChronosPipeline
name=sys.argv[1]; p=BaseChronosPipeline.from_pretrained(f"amazon/{name}",device_map="cpu"); d=np.load("emb_in.npz"); out={}
for k in d.files:
    t0=time.time(); e,_=p.embed([torch.tensor(x,dtype=torch.float32) for x in d[k]])
    out[k+"_mean"]=np.stack([v[0,:-2].mean(0).float().numpy() for v in e]); out[k+"_reg"]=np.stack([v[0,-2].float().numpy() for v in e])
    print(name,k,d[k].shape,"->",tuple(e[0].shape),out[k+"_mean"].shape,"%.1fs"%(time.time()-t0),flush=True)
np.savez(f"emb_{name}.npz",**out)
