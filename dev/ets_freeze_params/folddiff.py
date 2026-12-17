import pickle, numpy as np
from collections import Counter
base = pickle.load(open("base.pkl","rb")); br = pickle.load(open("branch.pkl","rb"))
def rel(a,b):
    a,b=np.asarray(a),np.asarray(b); return float(np.max(np.abs(a-b)/np.maximum(np.abs(a),1e-12)))
cnt=Counter(); big=[]
for k, fa in base["refits"].items():
    fb = br["refits"][k]
    if isinstance(fa,str) or isinstance(fb,str): cnt["refit error "+str(isinstance(fa,str))+str(isinstance(fb,str))]+=1; continue
    for i,(a,b) in enumerate(zip(fa,fb)):
        if a.get("error") or b.get("error"):
            cnt[f"err base={bool(a.get('error'))} branch={bool(b.get('error'))} base_deg={a.get('degenerate')}"]+=1
            big.append((k,i,"ERR",a.get("model"),a.get("error"),(b.get("error") or "")[:40])); continue
        same = a["model"]==b["model"] and a["params"]==b["params"] and np.array_equal(a["init_states"],b["init_states"]) and np.array_equal(a["pred"],b["pred"])
        if same: cnt["identical"]+=1; continue
        d=b["loglik"]-a["loglik"]; r=rel(a["pred"],b["pred"])
        if a["degenerate"]: cnt["base degenerate, branch fixed" if not b["degenerate"] else "both degenerate"]+=1; big.append((k,i,"DEG",a["model"],b["model"],round(d,2),f"{r:.2e}", round(float(np.min(a["pred"])),1), round(float(np.min(b["pred"])),1))); continue
        tag = "noise (|dll|<=1e-3)" if abs(d)<=1e-3 else ("branch better" if d>0 else "branch WORSE")
        if a["model"]!=b["model"]: tag+=" model changed"
        cnt[tag]+=1
        if abs(d)>1e-3: big.append((k,i,tag,a["model"],b["model"],round(d,3),f"{r:.2e}"))
print(cnt)
for x in big: print(*x)
