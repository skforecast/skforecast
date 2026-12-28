"""Joint residual bootstrap: the same time index is drawn for every node, so the
cross-sectional dependence of the errors is kept. One-step in-sample residuals
are added to the point forecast (no recursive propagation)."""
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); import hrec
out_dir = sys.argv[2]
for model in ["lgbm_diff", "ets"]:
    d = pickle.load(open(f"{out_dir}/tourism_{model}.pkl", "rb"))
    S, names, tags_idx, store = d["S"], d["names"], d["tags_idx"], d["store"]
    n, m = S.shape; na = n - m
    level_of = np.empty(n, dtype=object)
    for k, idx in tags_idx.items(): level_of[idx] = k
    B, rows = 500, []
    rng = np.random.default_rng(123)
    A = S[:na].toarray(); C = np.hstack([np.eye(na), -A])
    for fold, st in store.items():
        yhat, resid, test = st["yhat"], st["resid"], st["test"]
        T, H = resid.shape[0], yhat.shape[1]
        idx = rng.integers(0, T, size=(H, B))
        joint = yhat[:, :, None] + np.transpose(resid[idx], (2, 0, 1))      # (n, H, B)
        indep = yhat[:, :, None] + np.stack(
            [resid[rng.integers(0, T, size=(H, B)), j] for j in range(n)])
        W, _ = hrec.shrunk_covariance(resid)
        CW = C @ W
        SP_mint = np.eye(n) - CW.T @ np.linalg.solve(CW @ C.T, C)
        SP_wls = hrec.projection_matrix(S, np.asarray(S.sum(axis=1)).ravel())
        smp = {"base_indep": indep, "base_joint": joint,
               "bu_joint": np.einsum("ij,jhb->ihb", S.toarray(), joint[na:]),
               "wls_struct_joint": np.einsum("ij,jhb->ihb", SP_wls, joint),
               "mint_shrink_joint": np.einsum("ij,jhb->ihb", SP_mint, joint),
               "mint_shrink_indep": np.einsum("ij,jhb->ihb", SP_mint, indep)}
        for k, s in smp.items():
            lo, hi = np.quantile(s, 0.1, axis=2), np.quantile(s, 0.9, axis=2)
            cov = (test >= lo) & (test <= hi)
            for i in range(n):
                rows.append((k, level_of[i], cov[i].mean(), (hi - lo)[i].mean()))
    iv = pd.DataFrame(rows, columns=["method", "level", "coverage", "width"])
    order = list(tags_idx.keys()); cols = ["base_indep", "base_joint", "bu_joint", "wls_struct_joint", "mint_shrink_joint", "mint_shrink_indep"]
    print(f"\n== {model}: cobertura del intervalo 80 % ==")
    print(iv.groupby(["level", "method"])["coverage"].mean().unstack()[cols].loc[order].round(3).to_string())
    w = iv.groupby(["level", "method"])["width"].mean().unstack()[cols].loc[order]
    print("anchura relativa a base_joint"); print(w.div(w["base_joint"], axis=0).round(3).to_string())
