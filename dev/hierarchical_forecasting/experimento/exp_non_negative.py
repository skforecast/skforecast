"""Cheap non-negativity: clip the bottom reconciled forecasts at 0 and re-sum with S."""
import sys, pickle, time
import numpy as np, scipy.sparse as sp, pandas as pd
o = sys.argv[1]
meths = ["bottom_up", "top_down", "ols", "wls_struct", "wls_var", "mint_shrink"]
def report(title, err_fn, S, recs, levels):
    m = S.shape[1]; rows = []
    base = err_fn("base")
    for k in meths:
        e0, e1, neg, n, sh = [], [], 0, 0, []
        for i, r in enumerate(recs):
            p = r[k]; b = p[-m:]
            assert np.abs(S @ b - p).max() < 1e-4 * max(1, np.abs(p).max()), k
            c = S @ np.maximum(b, 0)
            e0.append(err_fn(i, p)); e1.append(err_fn(i, c))
            neg += (b < -1e-9).sum(); n += b.size
            sh.append(100 * (c[0].sum() / p[0].sum() - 1))
        e0, e1 = np.mean(e0, 0), np.mean(e1, 0)
        rows.append([k, 100*neg/n, 100*(e0.mean()/base.mean()-1), 100*(e1.mean()/base.mean()-1),
                     100*(e0[0]/base[0]-1), 100*(e1[0]/base[0]-1), 100*(e0[-1]/base[-1]-1), 100*(e1[-1]/base[-1]-1), np.mean(sh)])
    print("\n" + title); print(pd.DataFrame(rows, columns=["method","neg_%","mean","mean_clip","total","total_clip","bottom","bottom_clip","total_shift_%"]).round(2).to_string(index=False))
# tourism
for tag in ["lgbm", "lgbm_diff", "ets"]:
    d = pickle.load(open(f"{o}/tourism_{tag}.pkl", "rb")); S = d["S"]; Y = d["Y"].to_numpy(); lv = list(d["tags_idx"].values())
    st = list(d["store"].values())
    assert np.array_equal(S[-S.shape[1]:].toarray(), np.eye(S.shape[1]))
    def f(i, p=None):
        if isinstance(i, str): return np.mean([f(j, st[j]["yhat"]) for j in range(len(st))], 0)
        tr = Y[:st[i]["train_end"]]; sc = np.abs(tr[4:] - tr[:-4]).mean(0)
        e = np.abs(st[i]["test"] - p).mean(1) / sc
        return np.array([e[ix].mean() for ix in lv])
    report(f"tourism {tag} (MASE, % vs base)", f, S, [s["rec"] for s in st], lv)
# M5
z = np.load(f"{o}/m5_base.npz"); S = sp.load_npz(f"{o}/m5_S.npz").tocsr(); m = S.shape[1]
assert (S[-m:] != sp.identity(m, format="csr")).nnz == 0
pos = {n: i for i, n in enumerate(z["names"])}; tg = pickle.load(open(f"{o}/m5_tags.pkl", "rb"))
lv = [np.array([pos[x] for x in v]) for v in tg.values()]
tr = z["train"]; sc = ((tr[1:] - tr[:-1])**2).mean(0); sc = np.where(sc > 0, sc, np.nan); te, yh = z["test"], z["yhat"]
def g(i, p=None):
    if isinstance(i, str): p = yh
    e = np.sqrt(((te - p)**2).mean(1) / sc); return np.array([np.nanmean(e[ix]) for ix in lv])
rec = {k: np.load(f"{o}/m5_ref_full_{k}.npy") for k in meths}
report("M5 (RMSSE, % vs base)", g, S, [rec], lv)
b = rec["ols"][-m:]; t = time.perf_counter(); S @ np.maximum(b, 0); print("clip+sum M5 ms", 1e3*(time.perf_counter()-t))
