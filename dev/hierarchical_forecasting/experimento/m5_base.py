"""
Experiment 2a: M5 (30 490 bottom series, 12 levels, 42 840 nodes).
Base forecasts for every node with one global skforecast model, saved to disk
for the reconciliation and timing script (m5_reconcile.py).

Usage: python m5_base.py <scripts_dir> <out_dir> <m5_parquet>
"""
import sys, time, pickle, warnings
import numpy as np, pandas as pd
import scipy.sparse as sp

scripts_dir, out_dir, m5_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, scripts_dir)
import hrec
from skforecast.recursive import ForecasterRecursiveMultiSeries
from skforecast.preprocessing import RollingFeatures
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")
H = 28
TRAIN_END = 1913          # d_1913: last training day of the validation phase
TRAIN_WINDOW = 400        # days of history given to the forecaster
LAGS = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]

t0 = time.perf_counter()
m5 = pd.read_parquet(m5_path, columns=["id", "item_id", "dept_id", "cat_id",
                                       "store_id", "state_id", "sales"])
dates = pd.DatetimeIndex(np.sort(m5.index.unique()))
d_code = dates.get_indexer(m5.index)
ids = m5["id"].astype(str)
id_code, id_uniques = pd.factorize(ids)
wide = np.zeros((len(dates), len(id_uniques)), dtype=np.float64)
wide[d_code, id_code] = m5["sales"].to_numpy()
attrs = m5.iloc[np.unique(id_code, return_index=True)[1]][
    ["item_id", "dept_id", "cat_id", "store_id", "state_id"]].astype(str).reset_index(drop=True)
attrs["total"] = "Total"
del m5
spec = [["total"], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
        ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
        ["store_id", "dept_id"], ["item_id"], ["item_id", "state_id"],
        ["item_id", "store_id"]]
S, names, tags, order = hrec.build_hierarchy(attrs, spec)
n, m = S.shape
na = n - m
assert len(set(names)) == n
# bottom columns in the order of the bottom rows of S
bottom_key = (attrs["item_id"] + "/" + attrs["store_id"]).to_numpy()
col_of = pd.Series(np.arange(m), index=bottom_key)
Yb = wide[:, col_of.loc[names[na:]].to_numpy()]
del wide
Y = np.asarray((S @ Yb.T).T)                       # (1969, 42840)
print(f"data ready {time.perf_counter() - t0:.1f}s  S={S.shape} nnz={S.nnz} "
      f"levels={ {k: len(v) for k, v in tags.items()} }", flush=True)

train = pd.DataFrame(Y[TRAIN_END - TRAIN_WINDOW:TRAIN_END],
                     index=dates[TRAIN_END - TRAIN_WINDOW:TRAIN_END], columns=list(names))
train.index.freq = "D"
test = Y[TRAIN_END:TRAIN_END + H].T                  # (n, H)

f = ForecasterRecursiveMultiSeries(
    estimator=LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63,
                            subsample=0.5, subsample_freq=1, colsample_bytree=0.8,
                            verbose=-1, random_state=1, n_jobs=8),
    lags=LAGS, window_features=RollingFeatures(stats=["mean", "mean"], window_sizes=[7, 28]),
    encoding="ordinal", transformer_series=StandardScaler())
t0 = time.perf_counter()
f.fit(train, store_in_sample_residuals=True)
t_fit = time.perf_counter() - t0
print(f"fit {t_fit:.1f}s", flush=True)
t0 = time.perf_counter()
p = f.predict(steps=H)
t_pred = time.perf_counter() - t0
print(f"predict {t_pred:.1f}s  rows={len(p)}", flush=True)
t0 = time.perf_counter()
yhat = p.pivot(columns="level", values="pred")[list(names)].to_numpy().T
# In-sample residuals in the original scale (stored ones are in the scale of
# the transformer, in training order and without index).
T_res = len(f.in_sample_residuals_[names[0]])
resid = np.empty((T_res, n))
for j, name in enumerate(names):
    resid[:, j] = f.in_sample_residuals_[name] * f.transformer_series_[name].scale_[0]
print(f"reshape + residuals {time.perf_counter() - t0:.1f}s  T_res={T_res}", flush=True)

tr = train.to_numpy()
np.savez(f"{out_dir}/m5_base.npz", yhat=yhat, resid=resid, test=test, train=tr,
         names=names.astype(str), t_fit=t_fit, t_pred=t_pred)
sp.save_npz(f"{out_dir}/m5_S.npz", S)
with open(f"{out_dir}/m5_tags.pkl", "wb") as fh:
    pickle.dump({k: np.asarray(v, dtype=str) for k, v in tags.items()}, fh)
print("saved")
