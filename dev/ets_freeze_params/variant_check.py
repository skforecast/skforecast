import sys, pickle, numpy as np
sys.argv = ["x", "nul"]
exec(open("run_cases.py").read().split("results = {")[0])
base = pickle.load(open("base.pkl","rb")); br = pickle.load(open("branch.pkl","rb"))
S = make_series()
def fmt(r): return "ERR" if r.get("error") else f"{r['loglik']:.3f}{'*DEG' if r['degenerate'] else ''}"
print("FULL FITS: case | base | branch | variant")
for name, case, kw in [("q_tozero_3","MAA",dict(model="MAA")),("sunspots_pos","MANd",dict(model="MAN",damped=True)),
                       ("q_dec_14","MANd",dict(model="MAN",damped=True)),("sunspots_pos","MAN",dict(model="MAN")),
                       ("q_tozero_1","MAA",dict(model="MAA")),("q_tozero_4","MAA",dict(model="MAA")),("q_tozero_6","MAA",dict(model="MAA"))]:
    y, m = S[name]; y = np.asarray(y, float)
    v = run_fit(y, m, dict(damped=False, **kw) if "damped" not in kw else kw, min(m if m > 1 else 4, 12))
    print(name, case, "|", fmt(base["fit"][(name,case)]), "|", fmt(br["fit"][(name,case)]), "|", fmt(v))
print("REFITS (loglik per fold): base / branch / variant")
for name, case, kw in [("q_dec_12","MAN",dict(model="MAN",damped=False)),("q_dec_16","MAN",dict(model="MAN",damped=False)),
                       ("d_low_2","MAM",dict(model="MAM",damped=False)),("sunspots_pos","MAN",dict(model="MAN",damped=False)),
                       ("d_low_1","MAMd",dict(model="MAM",damped=True)),
                       ("q_dec_4","auto",{}),("q_dec_16","auto",{}),("q_dec_17","auto",{}),("q_tozero_6","auto",{})]:
    y, m = S[name]; y = np.asarray(y, float); steps = min(m if m > 1 else 4, 12)
    v = run_manual_refits(y, m, kw, steps, len(y) - 4*steps, True)
    print(name, case)
    for tag, f in (("  base   ", base["refits"][(name,case,True)]), ("  branch ", br["refits"][(name,case,True)]), ("  variant", v)):
        print(tag, [fmt(r) for r in f], [round(float(np.min(r["pred"])),1) if not r.get("error") else None for r in f])
