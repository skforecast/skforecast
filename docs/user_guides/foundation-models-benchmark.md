---
template: foundation-benchmark.html
search:
  boost: 2
---

# Benchmark of foundation models

Every model of [Supported foundation models](foundation-models-catalog.md), measured with the same code, on the same data and on the same laptop. No model wins everywhere: the results tell which ones to try first, and the [script at the end](#compare-the-models-on-your-data) compares them on your own data. If foundation models are new to you, [Forecasting with foundation models](foundation-forecasting-models.ipynb) explains how they work and how to use them.

<!-- FOUNDATION-BENCHMARK -->

## How it was measured { #method }

- **Models**: one checkpoint of each supported model, the one used in its section of [Supported foundation models](foundation-models-catalog.md), created with `FoundationModel(model_id)` and no other argument, as a user gets it. Some models have more sizes, which can give another error and another time. The parameters are counted in the model that makes the forecast. No model is tuned or fine-tuned. One exception, which changes the time and not the forecasts: TabICL and TabPFN-TS forecast the series one after another in one process, because without an NVIDIA GPU their packages start up to eight, each with a copy of the model, and they do not fit in the memory of this laptop.
- **Cases**: the cases of the study behind [Which forecaster should I use?](../quick-start/choose-a-forecaster.md), on public datasets of `skforecast.datasets`: one series and several, hourly, daily, weekly, monthly and quarterly. Every model forecasts the same folds with [`backtesting_foundation`](../api/model_selection.md#skforecast.model_selection._validation.backtesting_foundation).
- **Error**: MASE of the median forecast, divided by the MASE of the seasonal naive forecast of the same case, and its geometric mean across cases. The quantile loss scores the quantiles 0.1 to 0.9, which every model can forecast, in the same way.
- **Interval of the gap**: the cases are resampled 5,000 times to see how much the gap between two models depends on the choice of datasets.
- **Time**: seconds of the whole backtest, which includes loading the weights, on a laptop (Apple M5, 16 GB of memory, no NVIDIA GPU) with other applications open. Each backend chooses its device. On a GPU the order can be another. A case is not measured when it takes more than 30 minutes or more than 12 GB of memory, or when it fails.

What it does not tell: there is one run per model, a result measures the model as skforecast calls it (the adapters are not compared here with a direct call to each backend), and the cases are those of one study, not a sample of every kind of series. The scripts, the result of every case and the versions of each run are in [`benchmarks/foundation_models`](https://github.com/skforecast/skforecast/tree/main/benchmarks/foundation_models) of the repository.

## Compare the models on your data { #compare-the-models-on-your-data }

The models share one interface, so comparing them is a loop. Replace the dataset with your series and keep the models whose license and cost fit your use.

```python
import pandas as pd
from skforecast.datasets import fetch_dataset
from skforecast.foundation import FoundationModel, ForecasterFoundation
from skforecast.model_selection import TimeSeriesFold, backtesting_foundation

data = fetch_dataset(name="vic_electricity").drop(columns="Date")
data = data.resample("h", closed="left", label="right").mean()
series = data["Demand"]

cv = TimeSeriesFold(steps=24, initial_train_size=len(series) - 24 * 14, refit=False)
model_ids = [
    "amazon/chronos-3-small",
    "google/timesfm-2.5-200m-pytorch",
    "NX-AI/TiRex-2",
]
results = []
for model_id in model_ids:
    forecaster = ForecasterFoundation(estimator=FoundationModel(model_id))
    metric, _ = backtesting_foundation(
        forecaster, series=series, cv=cv,
        metric="mean_absolute_scaled_error", show_progress=False,
    )
    results.append(metric.assign(model_id=model_id))

pd.concat(results)
```

Each model needs its backend installed: the command of each one is in [Supported foundation models](foundation-models-catalog.md).
