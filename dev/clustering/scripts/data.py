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
import numpy as np
d=fetch_dataset("m5",verbose=False); ids=np.random.default_rng(0).choice(d["id"].unique(),1500,replace=False)
d=d.loc[d["id"].isin(ids),["id","sales","sell_price"]]; d["sales"]=d["sales"].astype(float).where(d["sell_price"].notna())
w=d.reset_index().astype({"id":str}).pivot(index="datetime",columns="id",values="sales").asfreq("D")
w.loc[:,w.iloc[-600:].notna().all()].to_pickle("m5.pkl")
import os,urllib.request
os.makedirs("hf",exist_ok=True)
for k in ("m4_weekly","monash_electricity_weekly"): urllib.request.urlretrieve(f"https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/main/{k}/train-00000-of-00001.parquet",f"hf/{k}.parquet")
