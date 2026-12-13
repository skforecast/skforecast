"""
Aggregate the daily M5 sales (skforecast dataset `m5`) to the 70 store x department
series used by the experiments of the hierarchical reconciliation plan.

Usage: python prep_m5.py <m5_daily.parquet> <bottom.parquet>
The parquet is the file of `fetch_dataset('m5')`:
https://huggingface.co/datasets/skforecast/m5_daily/resolve/main/m5_daily.parquet
"""
import sys

import pandas as pd
import pyarrow.parquet as pq

src, out = sys.argv[1], sys.argv[2]
data = pq.read_table(src, columns=["datetime", "store_id", "dept_id", "sales"]).to_pandas()
data["store_id"] = data["store_id"].astype(str)
data["dept_id"] = data["dept_id"].astype(str)
bottom = (
    data.groupby(["datetime", "store_id", "dept_id"], observed=True)["sales"]
    .sum()
    .reset_index()
)
bottom["id"] = bottom["store_id"] + "__" + bottom["dept_id"]
wide = bottom.pivot(index="datetime", columns="id", values="sales").asfreq("D")
print(wide.shape, "missing:", int(wide.isna().sum().sum()))
wide.to_parquet(out)
