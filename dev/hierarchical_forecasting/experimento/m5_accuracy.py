"""Error by level on M5 (validation period d_1914 to d_1941, h=28) of the base
forecasts and of the reconciled ones saved by m5_reconcile.py (impl=proto)."""
import sys, pickle, os
import numpy as np, pandas as pd
out_dir = sys.argv[1]
d = np.load(f"{out_dir}/m5_base.npz")
yhat, test, train, names = d["yhat"], d["test"], d["train"], d["names"]
tags = pickle.load(open(f"{out_dir}/m5_tags.pkl", "rb"))
pos = {nm: i for i, nm in enumerate(names)}
print("fit s", float(d["t_fit"]), "predict s", float(d["t_pred"]), "train window", train.shape)
scale = ((train[1:] - train[:-1]) ** 2).mean(axis=0)          # naive 1-step MSE in the window
scale_abs = np.abs(train[1:] - train[:-1]).mean(axis=0)
ok = scale > 0
methods = ["base", "bottom_up", "top_down", "ols", "wls_struct", "wls_var", "mint_shrink"]
preds = {"base": yhat}
for mth in methods[1:]:
    p = f"{out_dir}/m5_ref_full_{mth}.npy"
    if os.path.exists(p):
        preds[mth] = np.load(p)
rows = {}
for mth, p in preds.items():
    rmsse = np.sqrt(((test - p) ** 2).mean(axis=1) / np.where(ok, scale, np.nan))
    rows[mth] = {lvl: np.nanmean(rmsse[[pos[x] for x in ids]]) for lvl, ids in tags.items()}
    rows[mth]["negativos (base)"] = int((p[-30490:] < -1e-9).sum())
tab = pd.DataFrame(rows)
lv = list(tags.keys())
tab.loc["Media de niveles"] = tab.loc[lv].mean()
print("series con escala 0 (sin ventas en la ventana):", int((~ok).sum()))
print("\nRMSSE por nivel (media sin ponderar de las series del nivel)")
print(tab.round(4).to_string())
print("\n% frente a base")
print(((tab.loc[lv + ["Media de niveles"]].div(tab.loc[lv + ["Media de niveles"], "base"], axis=0) - 1) * 100).round(1).to_string())
tab.to_csv(f"{out_dir}/m5_accuracy.csv")
