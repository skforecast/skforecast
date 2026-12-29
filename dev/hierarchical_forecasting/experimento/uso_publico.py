"""Real use in public GitHub code: distinct repos that instantiate each method (forks/copies of the libraries excluded)."""
import json, re, subprocess, time, urllib.request, collections, sys
from concurrent.futures import ThreadPoolExecutor
def search(q, pages):
    out = []
    for p in range(1, pages + 1):
        r = subprocess.run(["gh","api","-X","GET","search/code","-f",f"q={q}","-f","per_page=100","-f",f"page={p}"],capture_output=True,text=True,encoding="utf-8")
        try: d = json.loads(r.stdout)
        except Exception: print("ERR", r.stderr[:150]); break
        if "items" not in d: print("ERR", str(d)[:150]); break
        out += [(i["repository"]["full_name"], i["path"], i["html_url"], i["repository"]["fork"]) for i in d["items"]]
        if len(d["items"]) < 100: break
        time.sleep(2)
    return out
def text(it):
    u = it[2].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
    try: return it, urllib.request.urlopen(u, timeout=15).read().decode("utf-8", "ignore")
    except Exception: return it, None
def run(title, qs, lib, pats):
    items = {}
    for q, n in qs:
        for i in search(q, n): items[(i[0], i[1])] = i
        time.sleep(2)
    keep = [i for i in items.values() if not i[3] and not re.search(lib, i[0] + "/" + i[1], re.I)]
    seen, by = set(), collections.defaultdict(set); bad = 0
    with ThreadPoolExecutor(16) as ex:
        for it, t in ex.map(text, keep):
            if t is None: bad += 1; continue
            t = t.replace('\\"', '"')
            h = hash(re.sub(r"\s+", "", t)[:20000])
            if h in seen: continue
            seen.add(h)
            for k, p in pats.items():
                if re.search(p, t): by[k].add(it[0])
    allr = set().union(*by.values()) if by else set()
    print(f"\n## {title}: files {len(items)}, after excluding library copies/forks {len(keep)}, unreadable {bad}, distinct repos with any method {len(allr)}")
    for k, v in sorted(by.items(), key=lambda x: -len(x[1])): print(f"{len(v):4d} {100*len(v)/max(1,len(allr)):5.0f}%  {k}")
M = lambda m: r"MinTrace(?:Sparse)?\([^)]*['\"]%s['\"]" % m
which = sys.argv[1]
if which == "hf":
    run("hierarchicalforecast", [('"hierarchicalforecast.methods" extension:py',3), ('"hierarchicalforecast.methods" extension:ipynb',3)], r"nixtla/|hierarchicalforecast/|/nbs/|site-packages|hierarchicalforecast$",
     {"BottomUp": r"BottomUp(?:Sparse)?\(", "TopDown (any)": r"TopDown(?:Sparse)?\(", "TopDown forecast_proportions": r"TopDown(?:Sparse)?\([^)]*forecast_proportions", "TopDown average_proportions/proportion_averages": r"TopDown(?:Sparse)?\([^)]*(average_proportions|proportion_averages)", "MiddleOut": r"MiddleOut(?:Sparse)?\(", "MinTrace (any)": r"MinTrace(?:Sparse)?\(", "MinTrace ols": M("ols"), "MinTrace wls_struct": M("wls_struct"), "MinTrace wls_var": M("wls_var"), "MinTrace mint_shrink": M("mint_shrink"), "MinTrace mint_cov": M("mint_cov"), "MinTrace nonnegative=True": r"MinTrace\([^)]*nonnegative\s*=\s*True", "ERM": r"\bERM\(", "intervals/level in reconcile": r"\.reconcile\([^)]*level\s*="})
elif which == "fable":
    run("fable (R)", [("reconcile min_trace aggregate_key language:R",2), ("reconcile bottom_up aggregate_key language:R",2), ("reconcile min_trace aggregate_key extension:Rmd",2), ("reconcile bottom_up aggregate_key extension:Rmd",1), ("reconcile min_trace aggregate_key extension:qmd",1)], r"tidyverts/|fabletools/|robjhyndman/|/fpp3",
     {"bottom_up": r"bottom_up\(", "top_down": r"top_down\(", "middle_out": r"middle_out\(", "min_trace (any)": r"min_trace\(", "ols": r"min_trace\([^)]*['\"]ols", "wls_var (or default)": r"min_trace\([^)]*['\"]wls_var|min_trace\(\s*\w+\s*\)", "wls_struct": r"min_trace\([^)]*['\"]wls_struct", "mint_shrink": r"min_trace\([^)]*['\"]mint_shrink", "mint_cov": r"min_trace\([^)]*['\"]mint_cov"})
else:
    run("hts (R)", [("forecast hts method fmethod language:R",2), ('"library(hts)" forecast language:R',2), ('"library(hts)" forecast extension:Rmd',2)], r"earowang/|/hts/R/|/hts/tests|cran/",
     {"bu": r"method\s*=\s*['\"]bu['\"]", "comb (optimal)": r"method\s*=\s*['\"]comb['\"]|combinef\(|MinT\(", "MinT shr/sam": r"MinT\(|covariance\s*=\s*['\"](shr|sam)", "weights ols": r"weights\s*=\s*['\"]ols", "weights wls": r"weights\s*=\s*['\"]wls", "weights nseries (wls_struct)": r"weights\s*=\s*['\"]nseries", "weights mint": r"weights\s*=\s*['\"]mint", "top-down (tdfp/tdgsa/tdgsf)": r"['\"]td(fp|gsa|gsf)['\"]", "tdfp": r"['\"]tdfp['\"]", "mo": r"method\s*=\s*['\"]mo['\"]", "nonnegative": r"nonnegative\s*=\s*T"})
