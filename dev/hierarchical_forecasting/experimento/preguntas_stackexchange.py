"""Stack Exchange questions about hierarchical forecasting, classified by method with regular expressions."""
import json, urllib.request, urllib.parse, gzip, time, re, html
def get(u):
    r = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"}); b = urllib.request.urlopen(r, timeout=30).read()
    try: b = gzip.decompress(b)
    except OSError: pass
    return json.loads(b)
seen = {}
Q = ["hierarchical forecasting","forecast reconciliation","hierarchical time series forecast","top-down forecast","bottom-up forecast","MinT reconciliation","hts forecast.gts","grouped time series forecast","scikit-hts","hierarchicalforecast","fable reconcile"]
for site in ["stackoverflow","stats","datascience"]:
    for q in Q:
        d = get("https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode(dict(site=site,q=q,pagesize=100,order="desc",sort="relevance",filter="withbody")))
        for i in d["items"]: seen[(site,i["question_id"])] = i
        time.sleep(.3)
print("quota left", d["quota_remaining"])
rel = []
for k,i in seen.items():
    t = html.unescape(re.sub("<[^>]+>"," ",i["title"]+" "+i["body"])).lower()
    if re.search(r"forecast|predict", t) and re.search(r"\bhts\b|\bgts\b|reconcil|scikit-hts|hierarchicalforecast|hierarchical (time.?series|forecast)|grouped time.?series|aggregate_key|(top.?down|bottom.?up).{0,80}forecast|forecast.{0,80}(top.?down|bottom.?up)", t) and not re.search(r"cluster|dendro|hclust", t): rel.append((k,i,t))
print("candidates", len(seen), "relevant", len(rel), "views", sum(i["view_count"] for _,i,_ in rel))
P = {"bottom-up":r"bottom.?up|['\"]bu['\"]","top-down":r"top.?down|\btd(fp|gsa|gsf)\b","middle-out":r"middle.?out|['\"]mo['\"]","optimal/MinT/comb":r"\bmint\b|min_trace|mintrace|optimal (combination|reconcil)|combinef|['\"]comb['\"]|trace minim","ols":r"\bols\b","wls":r"\bwls","non-negative/positive":r"non.?negativ|negative forecast|positive forecast|forecasts? (to be |are )?negativ","intervals/probabilistic":r"prediction interval|confidence interval|probabilistic|quantile","temporal hierarchy":r"temporal hierarch|thief|temporal aggreg","exog/regressors":r"xreg|exogenous|regressor"}
for n,p in P.items():
    h = [i for _,i,t in rel if re.search(p,t)]; print(f"{len(h):4d} questions {sum(x['view_count'] for x in h):7d} views  {n}")
for (s,k),i,_ in sorted(rel,key=lambda x:-x[1]["view_count"])[:25]: print(s,k,i["view_count"],i["score"],time.strftime("%Y",time.gmtime(i["creation_date"])),html.unescape(i["title"])[:110])
