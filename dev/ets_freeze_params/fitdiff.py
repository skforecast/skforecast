import pickle, numpy as np
from collections import Counter
base = pickle.load(open("base.pkl","rb")); br = pickle.load(open("branch.pkl","rb"))
def rel(a,b):
    a,b=np.asarray(a),np.asarray(b); return float(np.max(np.abs(a-b)/np.maximum(np.abs(a),1e-12)))
rows=[]
for k,a in base["fit"].items():
    b=br["fit"][k]
    if a.get("error") or b.get("error"): continue
    if a["model"]==b["model"] and a["params"]==b["params"] and np.array_equal(a["init_states"],b["init_states"]) and np.array_equal(a["pred"],b["pred"]): continue
    rows.append((k, a["model"], b["model"], b["loglik"]-a["loglik"], rel(a["pred"],b["pred"])))
bins=Counter()
for r in rows:
    d=r[3]; bins["ll better >1e-3" if d>1e-3 else "ll worse < -1e-3" if d<-1e-3 else "ll |d|<=1e-3"]+=1
print(bins)
print(Counter("same model" if r[1]==r[2] else "model changed" for r in rows))
print(Counter("<1e-6" if r[4]<1e-6 else "<1e-3" if r[4]<1e-3 else ">=1e-3" for r in rows))
print(Counter(k[1] for k,*_ in rows))
for r in sorted(rows, key=lambda r: -r[4])[:25]: print(r[0], r[1], r[2], f"dll={r[3]:.3g}", f"pred rel={r[4]:.2e}")
