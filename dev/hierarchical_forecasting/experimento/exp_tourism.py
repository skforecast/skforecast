"""
Experiment 1: Australian tourism (quarterly, 304 bottom series, 425 nodes).
Base forecasts with skforecast, reconciliation with the prototype (hrec.py)
and with hierarchicalforecast, error by level of the hierarchy.

Usage: python exp_tourism.py <scripts_dir> <out_dir> <model: lgbm|ets>
"""
import sys, time, json, pickle, warnings
import numpy as np, pandas as pd

scripts_dir, out_dir, model_name = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, scripts_dir)
import hrec
from skforecast.datasets import fetch_dataset
from skforecast.recursive import ForecasterRecursiveMultiSeries, ForecasterStats
from skforecast.stats import Ets
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from hierarchicalforecast.methods import BottomUp, TopDown, MinTrace

warnings.filterwarnings("ignore")
H, M_SEAS = 4, 4
TRAIN_SIZES = [60, 64, 68, 72, 76]
LAGS = 8

# ---------------------------------------------------------------- data
df = fetch_dataset("australia_tourism", raw=False, verbose=False).reset_index()
df["Country"] = "Australia"
spec = [["Country"], ["Country", "State"], ["Country", "Purpose"],
        ["Country", "State", "Region"], ["Country", "State", "Purpose"],
        ["Country", "State", "Region", "Purpose"]]
attrs = ["Country", "State", "Region", "Purpose"]
bottom = df[attrs].drop_duplicates().reset_index(drop=True)
S, names, tags, order = hrec.build_hierarchy(bottom, spec)
n, m = S.shape
na = n - m
bottom_ids = bottom[attrs].astype(str).agg("/".join, axis=1)
df["id"] = df[attrs].astype(str).agg("/".join, axis=1)
Yb = df.pivot(index="date_time", columns="id", values="Trips")[list(names[na:])]
Y = pd.DataFrame((S @ Yb.to_numpy().T).T, index=pd.DatetimeIndex(Yb.index, freq="QS"),
                 columns=list(names))
S_dense = S.toarray()
pos = {name: i for i, name in enumerate(names)}
tags_idx = {k: np.array([pos[v] for v in vals]) for k, vals in tags.items()}
level_of = np.empty(n, dtype=object)
for k, idx in tags_idx.items():
    level_of[idx] = k


# ---------------------------------------------------------------- base models
def base_lgbm(train):
    f = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1,
                                random_state=1, n_jobs=4),
        lags=LAGS, encoding="ordinal", transformer_series=StandardScaler())
    f.fit(train, store_in_sample_residuals=True)
    p = f.predict(steps=H)
    yhat = p.pivot(columns="level", values="pred")[list(names)].to_numpy().T
    # In-sample residuals, aligned in time and in the original scale: they are
    # not available as such in the forecaster, they are rebuilt here.
    X, _ = f.create_train_X_y(train)
    pred_t = f.estimator.predict(X)
    codes = X["_level_skforecast"].to_numpy()
    fitted = np.full((len(train), n), np.nan)
    tpos = train.index.get_indexer(X.index)
    for name in names:
        mask = codes == f.encoding_mapping_[name]
        tr = f.transformer_series_[name]
        fitted[tpos[mask], pos[name]] = tr.inverse_transform(
            pred_t[mask].reshape(-1, 1)).ravel()
    return yhat, fitted, f


def base_lgbm_diff(train):
    # Same global model with differentiation=1 (trees cannot extrapolate a trend).
    f = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1,
                                random_state=1, n_jobs=4),
        lags=LAGS, encoding="ordinal", transformer_series=StandardScaler(),
        differentiation=1)
    f.fit(train, store_in_sample_residuals=True)
    p = f.predict(steps=H)
    yhat = p.pivot(columns="level", values="pred")[list(names)].to_numpy().T
    # Stored residuals: transformed (and differenced) scale, training order,
    # no index. A one-step residual is the same with or without differencing,
    # and StandardScaler is linear, so residual_original = residual * scale_.
    fitted = np.full((len(train), n), np.nan)
    for name in names:
        r = f.in_sample_residuals_[name] * f.transformer_series_[name].scale_[0]
        fitted[-len(r):, pos[name]] = train[name].to_numpy()[-len(r):] - r
    return yhat, fitted, f


def _ets_one(y):
    fs = ForecasterStats(estimator=Ets(m=M_SEAS, model="ZZZ"))
    fs.fit(y)
    est = fs.estimators_[0]
    return fs.predict(steps=H).to_numpy(), np.asarray(est.fitted_values_, dtype=float)


def base_ets(train):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=8)(delayed(_ets_one)(train[c]) for c in names)
    yhat = np.vstack([r[0] for r in res])
    fitted = np.column_stack([r[1] for r in res])
    return yhat, fitted, None


base_fn = {"lgbm": base_lgbm, "lgbm_diff": base_lgbm_diff, "ets": base_ets}[model_name]

# ---------------------------------------------------------------- loop
METHODS = ["bottom_up", "top_down", "ols", "wls_struct", "wls_var", "mint_shrink"]
HF = {
    "bottom_up": lambda: BottomUp(),
    "top_down": lambda: TopDown(method="average_proportions"),
    "ols": lambda: MinTrace(method="ols"),
    "wls_struct": lambda: MinTrace(method="wls_struct"),
    "wls_var": lambda: MinTrace(method="wls_var"),
    "mint_shrink": lambda: MinTrace(method="mint_shrink"),
}
rows, diffs, timings, extra = [], [], [], {"lambda": [], "negatives": {}, "T_resid": []}
store = {}
for fold, ts in enumerate(TRAIN_SIZES):
    train, test = Y.iloc[:ts], Y.iloc[ts:ts + H]
    t0 = time.perf_counter()
    yhat, fitted, fobj = base_fn(train)
    t_base = time.perf_counter() - t0
    ok = ~np.isnan(fitted).any(axis=1)
    y_ins = train.to_numpy()[ok]            # (T_res, n)
    fit_ins = fitted[ok]
    resid = y_ins - fit_ins
    extra["T_resid"].append(int(resid.shape[0]))
    props = hrec.top_down_proportions(train.to_numpy()[:, na:], train.to_numpy()[:, 0])
    out = {"base": yhat}
    for meth in METHODS:
        t0 = time.perf_counter()
        rec, info = hrec.reconcile(yhat, S, method=meth, residuals=resid,
                                   proportions=props, return_info=True)
        t_proto = time.perf_counter() - t0
        if "lambda" in info:
            extra["lambda"].append(info["lambda"])
        t0 = time.perf_counter()
        try:
            hf = HF[meth]().fit_predict(S=S_dense, y_hat=yhat, y_insample=y_ins.T,
                                        y_hat_insample=fit_ins.T, tags=tags_idx)["mean"]
            err = None
        except Exception as e:  # noqa
            hf, err = None, f"{type(e).__name__}: {str(e)[:150]}"
        t_hf = time.perf_counter() - t0
        out[meth] = rec
        diffs.append({"fold": fold, "method": meth,
                      "max_abs_diff": None if hf is None else float(np.abs(rec - hf).max()),
                      "max_rel_diff": None if hf is None else float(
                          (np.abs(rec - hf) / np.maximum(np.abs(hf), 1e-9)).max()),
                      "hf_error": err})
        timings.append({"fold": fold, "method": meth, "proto_s": t_proto, "hf_s": t_hf})
        extra["negatives"].setdefault(meth, 0)
        extra["negatives"][meth] += int((rec[na:] < 0).sum())
        assert np.allclose(rec[:na], S[:na] @ rec[na:]), meth  # coherence
    # mint_cov with n > T: sample covariance is singular
    if fold == 0:
        try:
            hrec.reconcile(yhat, S, method="mint_cov", residuals=resid)
            extra["mint_cov_proto"] = "ok"
        except Exception as e:  # noqa
            extra["mint_cov_proto"] = f"{type(e).__name__}: {str(e)[:120]}"
        try:
            MinTrace(method="mint_cov").fit_predict(S=S_dense, y_hat=yhat, y_insample=y_ins.T,
                                                    y_hat_insample=fit_ins.T)
            extra["mint_cov_hf"] = "ok"
        except Exception as e:  # noqa
            extra["mint_cov_hf"] = f"{type(e).__name__}: {str(e)[:120]}"
        extra["mint_cov_rank"] = int(np.linalg.matrix_rank(np.cov(resid.T)))
    # metrics
    tr = train.to_numpy()
    scale_mae = np.abs(tr[M_SEAS:] - tr[:-M_SEAS]).mean(axis=0)
    scale_mse = ((tr[M_SEAS:] - tr[:-M_SEAS]) ** 2).mean(axis=0)
    yt = test.to_numpy().T
    for meth, pred in out.items():
        mase = np.abs(yt - pred).mean(axis=1) / scale_mae
        rmsse = np.sqrt(((yt - pred) ** 2).mean(axis=1) / scale_mse)
        mae = np.abs(yt - pred).mean(axis=1)
        for i in range(n):
            rows.append((fold, meth, level_of[i], names[i], mase[i], rmsse[i], mae[i]))
    store[fold] = {"yhat": yhat, "resid": resid, "y_ins": y_ins, "fit_ins": fit_ins,
                   "test": yt, "train_end": ts, "rec": out, "t_base": t_base}
    print(f"fold {fold} train={ts} base {t_base:.1f}s T_resid={resid.shape[0]}", flush=True)

res = pd.DataFrame(rows, columns=["fold", "method", "level", "node", "mase", "rmsse", "mae"])
level_order = list(tags.keys())
tab = {}
for metric in ["mase", "rmsse"]:
    t = res.groupby(["level", "method"])[metric].mean().unstack("method").loc[
        level_order, ["base"] + METHODS]
    t.loc["Media de niveles"] = t.mean(axis=0)
    tab[metric] = t
    print(f"\n== {metric.upper()} por nivel ({model_name}) ==")
    print(t.round(4).to_string())
    rel = (t.div(t["base"], axis=0) - 1) * 100
    print(f"\n== {metric.upper()}: % frente a base ==")
    print(rel.round(1).to_string())
# per-fold variability of the level average
per_fold = res.groupby(["fold", "level", "method"])["mase"].mean().groupby(
    ["fold", "method"]).mean().unstack("method")[["base"] + METHODS]
print("\n== MASE media de niveles, por fold ==")
print(per_fold.round(4).to_string())
dd = pd.DataFrame(diffs)
print("\n== diferencia prototipo vs hierarchicalforecast (max sobre folds) ==")
print(dd.groupby("method")[["max_abs_diff", "max_rel_diff"]].max().to_string())
print(dd[dd.hf_error.notna()][["method", "hf_error"]].drop_duplicates().to_string())
tt = pd.DataFrame(timings).groupby("method")[["proto_s", "hf_s"]].median() * 1000
print("\n== tiempo de reconciliar un fold, ms (mediana) ==")
print(tt.round(2).to_string())
print("\nextra:", json.dumps(extra, default=str)[:1500])
with open(f"{out_dir}/tourism_{model_name}.pkl", "wb") as fh:
    pickle.dump({"res": res, "tab": tab, "per_fold": per_fold, "diffs": dd,
                 "timings": timings, "extra": extra, "store": store,
                 "names": names, "tags_idx": tags_idx, "S": S, "Y": Y}, fh)
