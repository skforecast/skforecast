"""Checks added after the independent review of the study (2026-12-29).

Usage: python exp_review.py <folder of hrec.py> <folder with tourism_lgbm.pkl,
tourism_lgbm_diff.pkl, m5_base.npz, m5_S.npz and m5_tags.pkl> <part>

Parts:
weights    Tourism: weights from the errors of a backtesting (24 quarters):
           wls_var, and mint_shrink with and without centring the errors.
intervals  Tourism: coverage of the recipe of section 6.6 with the public
           ConformalIntervalCalibrator, plain and with the adjusted coverage.
insample   Tourism: the same comparison of mint_shrink with the in-sample
           residuals of section 5.2, for the three base models.
m5         M5, 42 840 nodes: mint_shrink with and without centring, both with
           the relative floor.
small      top_down in three levels, clipping before or after sharing, scale
           invariance of the variance floor, horizons in the interval recipe.
"""
import os, pickle, sys, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0, sys.argv[1])
import hrec
warnings.filterwarnings("ignore")
out, part = sys.argv[2], sys.argv[3]
CAL, COV = 24, 0.8


def mint_uncentred(y_hat, S, E, floor=2e-8, relative=True):
    """
    MinT shrink with the second moment of the errors (fabletools, `min_trace`),
    in the low rank form: no n x n matrix is created. E is (dates, nodes).
    """
    n, m = S.shape; na = n - m; A = S[:na]; T = len(E)
    var = (E**2).mean(0)
    fl = floor * var.mean() if relative else floor
    varf = np.maximum(var, fl)
    Z = E / np.sqrt(varf)
    G = Z @ Z.T; s2, s4 = (Z**2).sum(0), (Z**4).sum(0)
    off2 = (G**2).sum() - (s2**2).sum()              # sum of (Z'Z)_ij^2, i != j
    num = ((((Z**2).sum(1))**2).sum() - s4.sum() - off2 / T) / (T * (T - 1))
    lam = float(np.clip(num / (off2 / T**2), 0, 1))
    k = (1 - lam) / T; d = varf - (1 - lam) * var
    ECt = E[:, :na] - (A @ E[:, na:].T).T
    M = (A.multiply(d[None, na:]).tocsr() @ A.T).toarray()
    M[np.diag_indices(na)] += d[:na]; M += k * (ECt.T @ ECt)
    sc = 1 / np.sqrt(np.diag(M)); M *= sc[:, None]; M *= sc[None, :]
    r = y_hat[:na] - A @ y_hat[na:]
    z = sc[:, None] * cho_solve(cho_factor(M, check_finite=False), sc[:, None] * r)
    rec = y_hat - k * (E.T @ (ECt @ z))
    rec[:na] -= d[:na, None] * z; rec[na:] += d[na:, None] * (A.T @ z)
    return rec, lam


def backtest(tag, fold, Y, ts):
    cache = f"{out}/{'conformal' if tag == 'lgbm_diff' else tag}_bt_{fold}.pkl"
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    from lightgbm import LGBMRegressor
    from sklearn.preprocessing import StandardScaler
    from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
    from skforecast.recursive import ForecasterRecursiveMultiSeries
    f = ForecasterRecursiveMultiSeries(
        estimator=LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1,
                                random_state=1, n_jobs=4),
        lags=8, encoding="ordinal", transformer_series=StandardScaler(),
        differentiation=1 if tag == "lgbm_diff" else None)
    cv = TimeSeriesFold(steps=4, initial_train_size=ts - CAL, refit=True,
                        fixed_train_size=False)
    _, bt = backtesting_forecaster_multiseries(
        forecaster=f, series=Y.iloc[:ts], cv=cv, metric="mean_absolute_error",
        n_jobs=1, show_progress=False, suppress_warnings=True)
    bt.to_pickle(cache)
    return bt


def tourism(tag):
    d = pickle.load(open(f"{out}/tourism_{tag}.pkl", "rb"))
    names = list(d["names"])
    for fold, st in d["store"].items():
        bt = backtest(tag, fold, d["Y"], st["train_end"]).rename_axis("date").reset_index()
        P, A = (bt.pivot(index="date", columns="level", values=c)[names].to_numpy().T
                for c in ("pred", "y_true"))
        yield d, st, P, A, pd.DatetimeIndex(np.sort(bt["date"].unique()))


if part == "weights":
    for tag in ("lgbm_diff", "lgbm"):
        res = {}
        for d, st, P, A, _ in tourism(tag):
            S, y, E = d["S"], np.asarray(st["yhat"]), (A - P).T
            tr = d["Y"].iloc[:st["train_end"]].to_numpy()
            sc = np.abs(tr[4:] - tr[:-4]).mean(0)
            rec = {"base": y,
                   "wls_var": hrec.reconcile(y, S, "wls_var", residuals=E),
                   "mint, centred": hrec.reconcile(y, S, "mint_shrink", residuals=E),
                   "mint, not centred": mint_uncentred(y, S, E)[0]}
            for k, p in rec.items():
                e = np.abs(st["test"] - p).mean(1) / sc
                res.setdefault(k, []).append([e[i].mean() for i in d["tags_idx"].values()])
        b = np.mean(res["base"], 0)
        print(f"\n{tag}: MASE, % change against the base forecasts")
        for k, v in res.items():
            v = np.mean(v, 0)
            print(f"  {k:18s} mean of levels {100*(v.mean()/b.mean()-1):+6.2f}"
                  f"   total {100*(v[0]/b[0]-1):+6.2f}")

if part == "insample":
    for tag in ("lgbm_diff", "lgbm", "ets"):
        d = pickle.load(open(f"{out}/tourism_{tag}.pkl", "rb")); S = d["S"]; res = {}
        for st in d["store"].values():
            y, E = np.asarray(st["yhat"]), np.asarray(st["resid"], float)
            tr = d["Y"].iloc[:st["train_end"]].to_numpy()
            sc = np.abs(tr[4:] - tr[:-4]).mean(0)
            for k, p in {"base": y, "centred": mint_uncentred(y, S, E - E.mean(0))[0],
                         "not centred": mint_uncentred(y, S, E)[0]}.items():
                e = np.abs(st["test"] - p).mean(1) / sc
                res.setdefault(k, []).append([e[i].mean() for i in d["tags_idx"].values()])
        b = np.mean(res["base"], 0)
        for k in ("centred", "not centred"):
            v = np.mean(res[k], 0)
            print(f"{tag:10s} {k:12s} mean of levels {100*(v.mean()/b.mean()-1):+6.2f}"
                  f"   total {100*(v[0]/b[0]-1):+6.2f}")

if part == "intervals":
    from skforecast.preprocessing import ConformalIntervalCalibrator

    def adjusted(n):
        """Coverage for the calibrator so that its margin is the error number k."""
        return (np.ceil((n + 1) * COV - 1e-9) - 1) / (n - 1)

    def long(pred, dates, names):
        x = pd.DataFrame(pred.T, index=dates, columns=names).rename_axis(columns="level")
        x = x.stack().rename("pred").reset_index("level")
        return x.assign(lower_bound=x["pred"], upper_bound=x["pred"])[
            ["level", "lower_bound", "upper_bound"]]

    rows = []
    for d, st, P, A, dates in tourism("lgbm_diff"):
        S, y, names, h = d["S"], np.asarray(st["yhat"]), list(d["names"]), CAL // 2
        E = (A - P).T
        cases = {"wls_struct": (hrec.reconcile(P, S, "wls_struct"), A, dates,
                                hrec.reconcile(y, S, "wls_struct")),
                 "mint_split": (mint_uncentred(P, S, E[:h])[0][:, h:], A[:, h:], dates[h:],
                                mint_uncentred(y, S, E[:h])[0])}
        for k, (Pc, Ac, dt, new) in cases.items():
            n = Pc.shape[1]
            for name, q in (("plain", COV), ("adjusted", adjusted(n))):
                c = ConformalIntervalCalibrator(nominal_coverage=q)
                dt = pd.DatetimeIndex(dt, freq=d["Y"].index.freq)
                c.fit(y_true=pd.DataFrame(Ac.T, index=dt, columns=names),
                      y_pred_interval=long(Pc, dt, names))
                r = np.array([c.correction_factor_[x] for x in names])
                hit = np.abs(st["test"] - new) <= r[:, None]
                for lev, i in d["tags_idx"].items():
                    rows.append((lev, f"{k} {name}", hit[i].mean()))
    t = pd.DataFrame(rows, columns=["level", "case", "cov"])
    print("Coverage, nominal 0.80; adjusted value: n=24 %.3f, n=12 %.3f" % (adjusted(24), adjusted(12)))
    print(t.groupby(["level", "case"])["cov"].mean().unstack().loc[list(d["tags_idx"])].round(3).to_string())

if part == "m5":
    z = np.load(f"{out}/m5_base.npz"); S = sp.load_npz(f"{out}/m5_S.npz").tocsr()
    tags = pickle.load(open(f"{out}/m5_tags.pkl", "rb")); names = list(z["names"])
    pos = {a: i for i, a in enumerate(names)}
    E = z["resid"].astype(float); y = z["yhat"].astype(float); m = S.shape[1]
    t = time.perf_counter(); rec, lam = mint_uncentred(y, S, E)
    t = time.perf_counter() - t
    print("s", round(t, 1), "lambda", round(lam, 3), "incoherence",
          np.abs(S @ rec[-m:] - rec).max(), "zero variance series", int(((E**2).sum(0) == 0).sum()))
    tr = z["train"]; sc = ((tr[1:] - tr[:-1])**2).mean(0); sc = np.where(sc > 0, sc, np.nan)
    ref = np.load(f"{out}/m5_ref_full_mint_shrink.npy")
    f = lambda p: np.array([np.nanmean(np.sqrt(((z["test"] - p)**2).mean(1) / sc)[[pos[x] for x in v]])
                            for v in tags.values()])
    b = f(y)
    cen = mint_uncentred(y, S, E - E.mean(0))[0]
    for k, p in (("centred (section 5.5)", ref), ("centred, relative floor", cen),
                 ("not centred", rec)):
        v = f(p); print(f"{k:24s} mean of levels {100*(v.mean()/b.mean()-1):+.2f}  total {100*(v[0]/b[0]-1):+.2f}")
    ratio = np.abs(E.mean(0)[0]) / E.std(0)[0]
    print(f"in-sample residuals of the total: |mean| / sd = {ratio:.3f}")

if part == "small":
    def shares(total, mid, kids):
        mid = np.asarray(mid, float); P = total * mid / mid.sum()
        return P, [p * np.asarray(k, float) / np.sum(k) for p, k in zip(P, kids)]
    P, K = shares(130, [70, 35, 12], [[30, 25, 8], [20, 18], [10]])
    print("top_down, three levels:", P.round(4), [k.round(4) for k in K])
    P, K = shares(230, [120, 100], [[-10, 100], [50, 60]])
    print("clip after sharing: total", np.concatenate(K).clip(0).sum().round(2))
    P, K = shares(230, [120, 100], [[0, 100], [50, 60]])
    print("clip before sharing: total", np.concatenate(K).sum().round(2))

    rng = np.random.default_rng(0)
    S = sp.csr_matrix(np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]))
    F = rng.normal(size=(24, 1)) * [6, 4, 2, 2, 2]             # common factor: 0 < lambda < 1
    E = F + rng.normal(0.5, [3, 2, 1, 1, 1.5], (24, 5)); y = np.array([[33], [21], [10], [12], [9.]])
    for s in (1, 1e-3, 1e-5):
        print("scale", s, "total: floor 2e-8", *[
            (mint_uncentred(y * s, S, E * s, relative=r)[0][0, 0] / s).round(4) for r in (False, True)],
            "(absolute, relative)")
    # literal formula, dense, with the errors not centred
    T = len(E); C = E.T @ E / T; sd = np.sqrt(np.diag(C)); Z = E / sd; R = Z.T @ Z / T
    v = (Z**2).T @ (Z**2) - (Z.T @ Z)**2 / T; o = ~np.eye(5, dtype=bool)
    lam = np.clip(v[o].sum() / (T * (T - 1)) / (R[o]**2).sum(), 0, 1)
    W = (1 - lam) * C + lam * np.diag(np.diag(C)); D = S.toarray(); Wi = np.linalg.inv(W)
    lit = D @ np.linalg.solve(D.T @ Wi @ D, D.T @ Wi @ y)
    print("lambda", lam.round(3), "low rank against the literal formula:", np.abs(lit - mint_uncentred(y, S, E)[0]).max())

    e = np.cumsum(rng.normal(size=(20000, 24, 4)), axis=2)      # random walk errors
    q = np.sort(np.abs(e.reshape(20000, -1)), 1)[:, int(np.ceil(97 * COV)) - 1]
    new = np.abs(np.cumsum(rng.normal(size=(20000, 4)), axis=1))
    print("coverage by step, margin pooled over 4 steps:", (new <= q[:, None]).mean(0).round(2))
    q1 = np.sort(np.abs(e[:, :, 0]), 1)[:, int(np.ceil(25 * COV)) - 1]
    print("coverage by step, margin of a one step backtesting:", (new <= q1[:, None]).mean(0).round(2))
