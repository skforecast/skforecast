"""
Experiment 2b: reconciliation of the M5 base forecasts. One call per process,
so that the time and the peak memory of each method are measured in isolation.

Usage: python m5_reconcile.py <scripts_dir> <out_dir> <impl> <subset> <method>
  impl:   proto | hf_dense | hf_sparse
  subset: full (42 840 nodes) | ca (California: 15 300 nodes)
"""
import sys, time, json, pickle, os
import numpy as np
import scipy.sparse as sp
import psutil

scripts_dir, out_dir, impl, subset, method = sys.argv[1:6]
sys.path.insert(0, scripts_dir)
import hrec

d = np.load(f"{out_dir}/m5_base.npz")
S = sp.load_npz(f"{out_dir}/m5_S.npz").tocsr()
yhat, resid, train = d["yhat"], d["resid"], d["train"]
names = d["names"]
n, m = S.shape
na = n - m
if subset == "ca":
    with open(f"{out_dir}/m5_tags.pkl", "rb") as fh:
        tags = pickle.load(fh)
    bottom_cols = np.array(["/CA_" in s for s in names[na:]])
    inside = np.asarray(S[:, ~bottom_cols].sum(axis=1)).ravel() == 0
    rows = np.where(inside)[0]
    S = S[rows][:, bottom_cols].tocsr()
    yhat, resid, train = yhat[rows], resid[:, rows], train[:, rows]
    n, m = S.shape
    na = n - m
T = resid.shape[0]
y_ins = train[-T:]
props = hrec.top_down_proportions(train[:, na:], train[:, 0])
proc = psutil.Process()
rss0 = proc.memory_info().rss
t0 = time.perf_counter()
err = None
try:
    if impl == "proto":
        if method == "mint_shrink":
            rec = hrec.reconcile_mint_shrink_lowrank(yhat, S, resid)
        else:
            rec = hrec.reconcile(yhat, S, method=method, residuals=resid, proportions=props)
    elif impl == "proto_dense":      # dense n x n covariance, for reference
        rec = hrec.reconcile(yhat, S, method=method, residuals=resid, proportions=props)
    else:
        from hierarchicalforecast.methods import (BottomUp, BottomUpSparse, MinTrace,
                                                  MinTraceSparse)
        fit_ins = (y_ins - resid).T
        if impl == "hf_dense":
            Sd = S.toarray()
            t0 = time.perf_counter()
            r = BottomUp() if method == "bottom_up" else MinTrace(method=method)
            rec = r.fit_predict(S=Sd, y_hat=yhat, y_insample=y_ins.T, y_hat_insample=fit_ins)["mean"]
        else:
            r = BottomUpSparse() if method == "bottom_up" else MinTraceSparse(method=method)
            rec = r.fit_predict(S=S, y_hat=yhat, y_insample=y_ins.T, y_hat_insample=fit_ins)["mean"]
except Exception as e:  # noqa
    rec, err = None, f"{type(e).__name__}: {str(e)[:200]}"
elapsed = time.perf_counter() - t0
peak = proc.memory_info().peak_wset
out = {"impl": impl, "subset": subset, "method": method, "n": int(n), "m": int(m),
       "T": int(T), "seconds": round(elapsed, 3), "rss_before_gb": round(rss0 / 1e9, 2),
       "peak_gb": round(peak / 1e9, 2), "error": err}
ref_path = f"{out_dir}/m5_ref_{subset}_{method}.npy"
if rec is not None:
    rec = np.asarray(rec)
    out["coherence_max_abs"] = float(np.abs(rec[:na] - S[:na] @ rec[na:]).max())
    out["negatives_bottom"] = int((rec[na:] < -1e-9).sum())
    if impl == "proto":
        np.save(ref_path, rec)
    elif os.path.exists(ref_path):
        ref = np.load(ref_path)
        out["max_abs_diff_vs_proto"] = float(np.abs(rec - ref).max())
        out["max_rel_diff_vs_proto"] = float((np.abs(rec - ref) / np.maximum(np.abs(ref), 1.0)).max())
print(json.dumps(out), flush=True)
with open(f"{out_dir}/m5_timings.jsonl", "a") as fh:
    fh.write(json.dumps(out) + "\n")
