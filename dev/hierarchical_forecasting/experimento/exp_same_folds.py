"""Tourism: optimism of the error when the residuals used to estimate the
weights of MinT shrink come from the same folds where the error is measured.

Usage: python exp_same_folds.py <folder of hrec.py> <folder with the pickles
of exp_tourism.py>. MASE, change of the mean of levels and of the total with
respect to the base predictions, five origins of 4 quarters.

- same: residuals of the five folds, including the one evaluated.
- other: residuals of the other four folds (isolates the effect; it is not a
  valid evaluation in time order, some folds are later than the evaluated one).
- in_sample: one step in-sample residuals of each origin (section 5.2).
"""
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import hrec

for path in sorted(glob.glob(os.path.join(sys.argv[2], "tourism_*.pkl"))):
    d = pickle.load(open(path, "rb"))
    if not isinstance(d, dict) or "store" not in d:
        continue
    S, Y, tags, store = d["S"], d["Y"], d["tags_idx"], d["store"]
    folds = list(store)
    # Residuals as (dates, series); predictions are stored as (series, steps)
    R = {f: (np.asarray(store[f]["test"]) - np.asarray(store[f]["yhat"])).T
         for f in folds}
    err = {k: [] for k in ("base", "same", "other", "in_sample")}
    for f in folds:
        st = store[f]
        tr = Y.iloc[:st["train_end"]].to_numpy()
        scale = np.abs(tr[4:] - tr[:-4]).mean(axis=0)
        yhat = np.asarray(st["yhat"])
        preds = {
            "base": yhat,
            "same": hrec.reconcile(yhat, S, "mint_shrink",
                                   residuals=np.vstack([R[g] for g in folds])),
            "other": hrec.reconcile(yhat, S, "mint_shrink",
                                    residuals=np.vstack([R[g] for g in folds if g != f])),
            "in_sample": st["rec"]["mint_shrink"],
        }
        for k, p in preds.items():
            mase = np.abs(np.asarray(st["test"]) - p).mean(axis=1) / scale
            err[k].append([mase[idx].mean() for idx in tags.values()])
    m = {k: np.mean(v, axis=0) for k, v in err.items()}
    total = [len(i) for i in tags.values()].index(1)
    print(os.path.basename(path), "| base: mean of levels %.3f, total %.3f"
          % (m["base"].mean(), m["base"][total]))
    for k in ("same", "other", "in_sample"):
        print("  %-10s mean of levels %+6.1f %%   total %+6.1f %%" % (
            k, 100 * (m[k].mean() / m["base"].mean() - 1),
            100 * (m[k][total] / m["base"][total] - 1)))
