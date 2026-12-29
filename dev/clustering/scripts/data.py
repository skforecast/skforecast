import warnings;warnings.filterwarnings("ignore")
import pandas as pd
from skforecast.datasets import fetch_dataset
d=fetch_dataset("store_sales",verbose=False).reset_index(); print(d.head(2))
d["id"]=d["store"].astype(str)+"_"+d["item"].astype(str)
w=d.pivot(index="date",columns="id",values="sales").asfreq("D"); print(w.shape,w.isna().sum().sum()); w.to_pickle("store.pkl")
d=fetch_dataset("bdg2_daily",verbose=False); d.index.name="t"; d=d.reset_index()
w=d.pivot(index="t",columns="building_id",values="meter_reading").asfreq("D"); print(w.shape)
w.to_pickle("bdg_raw.pkl")
m=d.groupby("building_id")[["primaryspaceusage","site_id"]].first(); m.to_pickle("bdg_meta.pkl")
print(w.isna().mean().describe(), (w==0).mean().describe(), m.primaryspaceusage.value_counts().head(8))
