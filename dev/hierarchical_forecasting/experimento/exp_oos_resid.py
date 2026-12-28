"""Tourism, LightGBM with differentiation: W estimated from out-of-sample
residuals taken from the output of backtesting_forecaster_multiseries
(y_true - pred), instead of in-sample residuals."""
import sys, pickle, warnings, time
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); import hrec
out_dir = sys.argv[2]
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
warnings.filterwarnings("ignore")
d = pickle.load(open(f"{out_dir}/tourism_lgbm_diff.pkl", "rb"))
S, Y, names, tags_idx, store = d["S"], d["Y"], d["names"], d["tags_idx"], d["store"]
n, m = S.shape; na = n - m
level_of = np.empty(n, dtype=object)
for k, idx in tags_idx.items(): level_of[idx] = k
CAL = 24
rows = []
for fold, st in store.items():
    ts = st["train_end"]; train = Y.iloc[:ts]
    f = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=1, n_jobs=4),
        lags=8, encoding="ordinal", transformer_series=StandardScaler(), differentiation=1)
    cv = TimeSeriesFold(steps=4, initial_train_size=ts - CAL, refit=True, fixed_train_size=False)
    t0 = time.perf_counter()
    _, bt = backtesting_forecaster_multiseries(forecaster=f, series=train, cv=cv,
            metric="mean_absolute_error", n_jobs=1, show_progress=False, suppress_warnings=True)
    t_bt = time.perf_counter() - t0
    bt["resid"] = bt["y_true"] - bt["pred"]
    R = bt.pivot(columns="level", values="resid")[list(names)].to_numpy()       # (CAL, n)
    yhat, test = st["yhat"], st["test"]
    tr = train.to_numpy(); scale = np.abs(tr[4:] - tr[:-4]).mean(axis=0)
    out = {"base": yhat,
           "wls_var_in": st["rec"]["wls_var"], "mint_shrink_in": st["rec"]["mint_shrink"],
           "wls_var_oos": hrec.reconcile(yhat, S, "wls_var", residuals=R),
           "mint_shrink_oos": hrec.reconcile(yhat, S, "mint_shrink", residuals=R)}
    for k, p in out.items():
        mase = np.abs(test - p).mean(axis=1) / scale
        for i in range(n): rows.append((fold, k, level_of[i], mase[i]))
    print(f"fold {fold}: backtesting de calibracion {t_bt:.1f}s, residuos {R.shape}", flush=True)
res = pd.DataFrame(rows, columns=["fold", "method", "level", "mase"])
cols = ["base", "wls_var_in", "wls_var_oos", "mint_shrink_in", "mint_shrink_oos"]
t = res.groupby(["level", "method"])["mase"].mean().unstack()[cols].loc[list(tags_idx.keys())]
t.loc["Media de niveles"] = t.mean()
print(t.round(4).to_string()); print(((t.div(t["base"], axis=0) - 1) * 100).round(1).to_string())
