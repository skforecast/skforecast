import sys, pickle, numpy as np, importlib
sys.argv = ["x", "nul"]
src = open("run_cases.py").read().split("results = {")[0]
exec(src)
eb = importlib.import_module("skforecast.stats.exponential_smoothing._ets_base")
print("module", eb.__file__)
base = pickle.load(open("base.pkl","rb")); br = pickle.load(open("branch.pkl","rb"))
S = make_series()
T = {"N":0,"A":1,"M":2}
cases = [("q_tozero_3","MAA"),("sunspots_pos","MANd"),("q_dec_14","MANd"),("sunspots_pos","MAN"),
         ("q_tozero_1","MAA"),("q_tozero_4","MAA"),("q_tozero_6","MAA")]
for name, case in cases:
    a = base["fit"][(name, case)]; b = br["fit"][(name, case)]
    y = np.asarray(S[name][0], float); m = S[name][1]
    mod = a["model"]; err, tr, se = mod[0], mod[1], mod[-1]
    p = a["params"]
    out = eb._ets_likelihood(y, a["init_states"], m if se!="N" else 1, T[err], T[tr], T[se],
                             p["alpha"], p["beta"] or 0.0, p["gamma"] or 0.0, p["phi"] or 1.0)
    print(name, case, "base loglik", round(a["loglik"],3), "branch loglik", b.get("loglik") and round(b["loglik"],3),
          "| likelihood fn at base optimum ->", np.round(out[0],4) if np.ndim(out[0])==0 else out[0],
          "| min fitted", round(float(np.min(out[2])),4), "| init", np.round(a["init_states"],3)[:3], "alpha", round(p["alpha"],4))
