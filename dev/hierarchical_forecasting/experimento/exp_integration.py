"""
Experiment 1b (tourism): how reconciliation fits the existing skforecast flows.
 1. backtesting_forecaster_multiseries + reconciliation of its output.
 2. Coherent prediction intervals from predict_bootstrapping samples.
 3. The same reconciliation through the public API of hierarchicalforecast.

Usage: python exp_integration.py <scripts_dir> <out_dir>
"""
import sys, time, pickle, warnings, json
import numpy as np, pandas as pd

scripts_dir, out_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, scripts_dir)
import hrec
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")
d = pickle.load(open(f"{out_dir}/tourism_lgbm_diff.pkl", "rb"))
S, Y, names, tags_idx, store = d["S"], d["Y"], d["names"], d["tags_idx"], d["store"]
n, m = S.shape
na = n - m
H = 4
level_of = np.empty(n, dtype=object)
for k, idx in tags_idx.items():
    level_of[idx] = k
level_order = list(tags_idx.keys())


def make_forecaster():
    return ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1,
                                random_state=1, n_jobs=4),
        lags=8, encoding="ordinal", transformer_series=StandardScaler(), differentiation=1)


# ------------------------------------------------------------------ 1. backtesting
print("== 1. backtesting + reconciliacion del resultado ==")
cv = TimeSeriesFold(steps=H, initial_train_size=60, refit=True, fixed_train_size=False)
t0 = time.perf_counter()
metrics, preds = backtesting_forecaster_multiseries(
    forecaster=make_forecaster(), series=Y, cv=cv, metric="mean_absolute_error",
    n_jobs=1, show_progress=False, suppress_warnings=True)
t_bt = time.perf_counter() - t0
print("columns:", list(preds.columns), "rows:", len(preds), f"backtesting {t_bt:.1f}s")
# base forecasts of backtesting == manual loop of exp_tourism.py?
maxdiff = 0.0
for fold in range(5):
    pf = preds[preds["fold"] == fold]
    yh = pf.pivot(columns="level", values="pred")[list(names)].to_numpy().T
    maxdiff = max(maxdiff, np.abs(yh - store[fold]["yhat"]).max())
print("max abs diff base backtesting vs bucle manual:", maxdiff)
# Reconciliation of every fold at once: the methods without residuals have a
# fixed projection, so it is a single matrix product on the long output.
t0 = time.perf_counter()
wide = preds.set_index("level", append=True)["pred"].unstack("level")[list(names)]
rec = hrec.reconcile(wide.to_numpy().T, S, method="wls_struct").T
rec_long = pd.DataFrame(rec, index=wide.index, columns=wide.columns).stack().rename("pred_rec")
out = preds.set_index("level", append=True).join(rec_long)
t_rec = time.perf_counter() - t0
out = out.reset_index("level")
out["hier_level"] = out["level"].map(dict(zip(names, level_of)))
out["ae_base"] = (out["y_true"] - out["pred"]).abs()
out["ae_rec"] = (out["y_true"] - out["pred_rec"]).abs()
tab = out.groupby("hier_level")[["ae_base", "ae_rec"]].mean().loc[level_order]
tab["pct"] = (tab["ae_rec"] / tab["ae_base"] - 1) * 100
print(f"reconciliar las 8500 predicciones del backtesting (wls_struct): {t_rec*1000:.1f} ms")
print(tab.round(3).to_string())

# ------------------------------------------------------------------ 2. intervals
print("\n== 2. intervalos: muestras de predict_bootstrapping reconciliadas ==")
N_BOOT, Q = 500, (0.1, 0.9)


def sp_matrix_diag(w):
    return hrec.projection_matrix(S, w)


def sp_matrix_full(W):
    A = S[:na]
    C = np.hstack([np.eye(na), -A.toarray()])
    CW = C @ W
    return np.eye(n) - CW.T @ np.linalg.solve(CW @ C.T, C)


rows = []
t_boot = t_recs = 0.0
for fold, ts in enumerate([60, 64, 68, 72, 76]):
    train, test = Y.iloc[:ts], Y.iloc[ts:ts + H].to_numpy().T
    f = make_forecaster()
    f.fit(train, store_in_sample_residuals=True)
    t0 = time.perf_counter()
    boot = f.predict_bootstrapping(steps=H, n_boot=N_BOOT, use_in_sample_residuals=True,
                                   use_binned_residuals=False, random_state=123)
    t_boot += time.perf_counter() - t0
    bcols = [c for c in boot.columns if c.startswith("pred_boot")]
    # (n, H, B)
    arr = np.stack([boot[boot["level"] == nm][bcols].to_numpy() for nm in names])
    resid = store[fold]["resid"]
    W, lam = hrec.shrunk_covariance(resid)
    t0 = time.perf_counter()
    SP = {"wls_struct": sp_matrix_diag(np.asarray(S.sum(axis=1)).ravel()),
          "mint_shrink": sp_matrix_full(W)}
    samples = {"base": arr}
    for k, Pm in SP.items():
        samples[k] = np.einsum("ij,jhb->ihb", Pm, arr)
    t_recs += time.perf_counter() - t0
    # bottom-up of the samples: coherent, keeps the bottom marginals
    samples["bottom_up"] = np.einsum("ij,jhb->ihb", S.toarray(), arr[na:])
    for k, smp in samples.items():
        lo, hi = np.quantile(smp, Q[0], axis=2), np.quantile(smp, Q[1], axis=2)
        cov = ((test >= lo) & (test <= hi))
        width = hi - lo
        # coherence of the interval bounds: upper bound of total vs sum of bottoms
        for i in range(n):
            rows.append((fold, k, level_of[i], cov[i].mean(), width[i].mean()))
        if fold == 0:
            coh = np.abs(smp[:na] - np.einsum("ij,jhb->ihb", S[:na].toarray(), smp[na:])).max()
            print(f"  {k:12s} incoherencia max de las muestras: {coh:.2e}")
iv = pd.DataFrame(rows, columns=["fold", "method", "level", "coverage", "width"])
cov = iv.groupby(["level", "method"])["coverage"].mean().unstack("method").loc[level_order]
wid = iv.groupby(["level", "method"])["width"].mean().unstack("method").loc[level_order]
order = ["base", "bottom_up", "wls_struct", "mint_shrink"]
print(f"\ncobertura empirica del intervalo 80 % (nominal 0.80), {N_BOOT} muestras")
print(cov[order].round(3).to_string())
print("\nanchura media relativa a la base")
print(wid[order].div(wid["base"], axis=0).round(3).to_string())
print(f"\npredict_bootstrapping: {t_boot/5:.2f} s por fold; reconciliar {N_BOOT} muestras "
      f"x 2 metodos: {t_recs/5:.2f} s por fold")

# ------------------------------------------------------------------ 3. hierarchicalforecast API
print("\n== 3. mismo resultado con la API publica de hierarchicalforecast ==")
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, MinTrace
fold = 4
st = store[fold]
ts = st["train_end"]
f = make_forecaster()
f.fit(Y.iloc[:ts], store_in_sample_residuals=True)
pred = f.predict(steps=H)                                   # long: index date, level, pred
t0 = time.perf_counter()
Y_hat_df = (pred.rename_axis("ds").reset_index()
                .rename(columns={"level": "unique_id", "pred": "LGBM"}))
T_res = st["resid"].shape[0]
ins_index = Y.index[ts - T_res:ts]
Y_df = pd.DataFrame({
    "unique_id": np.repeat(names, T_res),
    "ds": np.tile(ins_index, n),
    "y": st["y_ins"].T.ravel(),
    "LGBM": st["fit_ins"].T.ravel()})
S_df = pd.DataFrame(S.toarray(), columns=list(names[na:]))
S_df.insert(0, "unique_id", names)
tags = {k: names[idx] for k, idx in tags_idx.items()}
hrec_obj = HierarchicalReconciliation(
    reconcilers=[BottomUp(), MinTrace(method="wls_struct"), MinTrace(method="mint_shrink")])
out_hf = hrec_obj.reconcile(Y_hat_df=Y_hat_df, Y_df=Y_df, S_df=S_df, tags=tags)
t_hf = time.perf_counter() - t0
print("columnas de salida:", list(out_hf.columns))
for col, meth in [("LGBM/BottomUp", "bottom_up"), ("LGBM/MinTrace_method-wls_struct", "wls_struct"),
                  ("LGBM/MinTrace_method-mint_shrink", "mint_shrink")]:
    a = out_hf.pivot(index="ds", columns="unique_id", values=col)[list(names)].to_numpy().T
    print(f"  {col:38s} max abs diff vs prototipo: {np.abs(a - st['rec'][meth]).max():.2e}")
print(f"tiempo (preparar tablas + reconcile): {t_hf:.2f} s")
