import pickle
import sys
from collections import Counter
import numpy as np

base = pickle.load(open("base.pkl", "rb"))
br = pickle.load(open("branch.pkl", "rb"))


def same_fit(a, b):
    if a.get("error") or b.get("error"):
        return a.get("error") == b.get("error")
    return (
        a["model"] == b["model"]
        and a["params"] == b["params"]
        and np.array_equal(a["init_states"], b["init_states"])
        and a["loglik"] == b["loglik"]
        and np.array_equal(a["pred"], b["pred"])
    )


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-12)))


print("=== fit + predict (full series) ===")
cnt = Counter()
rows = []
for key, a in base["fit"].items():
    b = br["fit"][key]
    w_diff = a["warnings"] != b["warnings"]
    if same_fit(a, b):
        cnt["identical" + (" (warnings differ)" if w_diff else "")] += 1
        if w_diff:
            rows.append(("WARN", key, a["warnings"], b["warnings"]))
        continue
    if a.get("error") or b.get("error"):
        cnt["error status differs"] += 1
        rows.append(("ERR", key, a.get("error"), b.get("error"), a.get("degenerate"), a.get("model"), b.get("model")))
        continue
    deg = a["degenerate"]
    cnt[f"differ, base degenerate={deg}"] += 1
    rows.append(("DIFF", key, a["model"], b["model"], deg, b["degenerate"],
                 round(a["loglik"], 4), round(b["loglik"], 4), f"{rel(a['pred'], b['pred']):.2e}",
                 float(np.min(a["pred"])), float(np.min(b["pred"]))))
print(dict(cnt), "of", len(base["fit"]))
deg_br = sum(1 for v in br["fit"].values() if not v.get("error") and v["degenerate"])
deg_base = sum(1 for v in base["fit"].values() if not v.get("error") and v["degenerate"])
print("degenerate fits: base", deg_base, "branch", deg_br)
for r in rows:
    print(*r)

print("\n=== backtesting_stats ===")
cnt = Counter()
bt_rel = []
for key, a in base["backtest"].items():
    b = br["backtest"][key]
    if a.get("error") or b.get("error"):
        same = a.get("error") == b.get("error")
    else:
        same = np.array_equal(a["pred"], b["pred"]) and a["mae"] == b["mae"]
    w_diff = a["warnings"] != b["warnings"]
    cnt[("identical" if same else "differ") + (" (warnings differ)" if w_diff else "")] += 1
    if not same:
        if a.get("error") or b.get("error"):
            print("ERR", key, a.get("error"), b.get("error"))
        else:
            r = rel(a["pred"], b["pred"])
            bt_rel.append((r, key))
            print("DIFF", key, "mae base", round(a["mae"], 4), "branch", round(b["mae"], 4),
                  "pred rel", f"{r:.1e}",
                  "min pred base", f"{np.min(a['pred']):.4g}", "branch", f"{np.min(b['pred']):.4g}")
    elif w_diff:
        print("WARN", key, a["warnings"], b["warnings"])
print(dict(cnt), "of", len(base["backtest"]))
bins = Counter()
for r, _ in bt_rel:
    bins["<1e-10" if r < 1e-10 else "<1e-6" if r < 1e-6 else "<1e-3" if r < 1e-3 else ">=1e-3"] += 1
print("backtest pred max rel diff bins:", dict(bins))

print("\n=== manual refits of the backtested models (per fold) ===")
cnt = Counter()
for key, fa in base["refits"].items():
    fb = br["refits"][key]
    if isinstance(fa, str) or isinstance(fb, str):
        print("REFIT ERR", key, fa if isinstance(fa, str) else "", fb if isinstance(fb, str) else "")
        continue
    for i, (a, b) in enumerate(zip(fa, fb)):
        if same_fit(a, b):
            cnt["identical"] += 1
            continue
        if a.get("error") or b.get("error"):
            cnt["error status differs"] += 1
            print("FOLD ERR", key, i, a.get("error"), b.get("error"), a.get("degenerate"))
            continue
        deg = a["degenerate"]
        cnt[f"differ, base degenerate={deg}"] += 1
        print("FOLD DIFF", key, i, a["model"], b["model"], "deg", deg, b["degenerate"],
              "loglik", round(a["loglik"], 4), round(b["loglik"], 4),
              "pred rel", f"{rel(a['pred'], b['pred']):.2e}",
              "min pred", f"{np.min(a['pred']):.4g}", f"{np.min(b['pred']):.4g}")
print(dict(cnt))
