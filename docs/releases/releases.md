# Changelog

All significant changes to this project are documented in this release file.

| Legend                                                     |                                       |
|:-----------------------------------------------------------|:--------------------------------------|
| <span class="badge text-bg-feature">Feature</span>         | New feature                           |
| <span class="badge text-bg-enhancement">Enhancement</span> | Improvement in existing functionality |
| <span class="badge text-bg-api-change">API Change</span>   | Changes in the API                    |
| <span class="badge text-bg-fix">Fix</span>                 | Bug fix                               |
| <span class="badge text-bg-docs">Docs</span>               | Documentation improvement             |



## 0.28.0 <small>In development</small> { id="0.28.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> Support for pandas 3: skforecast works with pandas 2.3 and 3 and returns the same predictions and metrics with both, except in the cases described in the user guide. [User guide](../faq/pandas-2-and-pandas-3.md) ([#1501](https://github.com/skforecast/skforecast/pull/1501))

+ <span class="badge text-bg-feature">Feature</span> New <code>[Chronos3Adapter]</code>, <code>[TimeH2OAdapter]</code>, <code>[ChakraTSAdapter]</code> and <code>[CIprotoAdapter]</code> add support for **Amazon Chronos-3** (`'amazon/chronos-3-*'` ids, with `chronos-forecasting` 3.0 or later), with past-only, known-future and categorical exogenous variables and any quantile level, **H2O.ai TimeH2O** (`'h2oai/timeh2o-*'` ids), with known-future numeric and categorical exogenous variables and any quantile level, **YHat Labs ChakraTS** (`'yhatlabs/ChakraTS-OS-10M'`) and **Continuous Intelligence ci-proto** (`'ContinuousIntelligence/ci-proto'`), both with past-only, known-future and categorical exogenous variables. The weights of TimeH2O and ChakraTS are licensed for non-commercial use only, and those of TimeH2O are gated on the Hugging Face Hub. [User guide](../user_guides/foundation-forecasting-models.ipynb#other-foundation-models) ([#1613](https://github.com/skforecast/skforecast/pull/1613), [#1563](https://github.com/skforecast/skforecast/pull/1563), [#1560](https://github.com/skforecast/skforecast/issues/1560), [#1561](https://github.com/skforecast/skforecast/pull/1561), [#1581](https://github.com/skforecast/skforecast/pull/1581), [#1532](https://github.com/skforecast/skforecast/pull/1532), [#1582](https://github.com/skforecast/skforecast/pull/1582))

+ <span class="badge text-bg-enhancement">Enhancement</span> Faster parallel backtesting and hyperparameter search: the forecaster is serialized once instead of once per fold, no more processes are started than there are folds, and `n_jobs='auto'` parallelizes a backtesting without refit when its predictions take long enough. A grid search of XGBoost with refit is 1.8 times faster, and a backtesting without refit with a `HistGradientBoostingRegressor` 2.4 times faster. [User guide](../faq/parallelization-skforecast.ipynb) ([#1503](https://github.com/skforecast/skforecast/pull/1503))

+ <span class="badge text-bg-enhancement">Enhancement</span> Faster `predict` and backtesting, with the same results: about 30% for `predict` with exogenous variables called many times (backtesting without refit) in <code>[ForecasterRecursive]</code>, faster with a `StandardScaler` as transformer, and improvements in <code>[ForecasterRecursiveMultiSeries]</code>, mostly with exogenous variables. ([#1516](https://github.com/skforecast/skforecast/pull/1516), [#1519](https://github.com/skforecast/skforecast/pull/1519), [#1530](https://github.com/skforecast/skforecast/pull/1530))

+ <span class="badge text-bg-api-change">API Change</span> skforecast now requires Python 3.11, numpy 2.0 and pandas 2.3. ([#1496](https://github.com/skforecast/skforecast/pull/1496), [#1500](https://github.com/skforecast/skforecast/pull/1500))

+ <span class="badge text-bg-api-change">API Change</span> Each `fit` of <code>[ForecasterRnn]</code> starts from the initial weights of the model: it continued training from the previous fit, so the refits of backtesting depended on the previous folds. The new argument `warm_start=True` keeps chaining the fits. ([#1515](https://github.com/skforecast/skforecast/pull/1515))

+ <span class="badge text-bg-fix">Fix</span> Wrong results with categorical features: <code>[ForecasterRecursiveMultiSeries]</code> gave wrong predictions, without a warning, with an exogenous variable of dtype `category` not included in `categorical_features`, and with CatBoost, refitting a fitted forecaster gave a different model and a parallel backtesting with refit could run forever. ([#1546](https://github.com/skforecast/skforecast/pull/1546), [#1548](https://github.com/skforecast/skforecast/pull/1548))

+ <span class="badge text-bg-fix">Fix</span> <code>[backtesting_forecaster]</code>, <code>[backtesting_stats]</code> and their hyperparameter searches gave wrong metrics, without a warning, when a fold of a timezone-aware series crossed a daylight saving time change and a predicted date was not in the series. ([#1556](https://github.com/skforecast/skforecast/pull/1556))

+ <span class="badge text-bg-docs">Docs</span> New FAQ pages: [pandas 2 and pandas 3](../faq/pandas-2-and-pandas-3.md), [How forecasters create the training matrices](../faq/how-forecasters-create-training-matrices.md) and [MASE and RMSSE: scaled error metrics](../faq/mase-rmsse-scaled-error-metrics.ipynb). ([#1510](https://github.com/skforecast/skforecast/pull/1510), [#1549](https://github.com/skforecast/skforecast/pull/1549), [#1594](https://github.com/skforecast/skforecast/pull/1594))

+ <span class="badge text-bg-docs">Docs</span> New page [Which forecaster should I use?](../quick-start/choose-a-forecaster.md): a few questions about your data give the script of your first comparison, with the forecasters to try first and the baseline to beat. ([#1550](https://github.com/skforecast/skforecast/pull/1550))

!!! warning "Before upgrading"

    Some results change, and some environments and code need to be updated (see **Added**, **Changed** and **Fixed**):

    + Dependencies: skforecast requires Python 3.11, numpy 2.0 and pandas 2.3, and supports pandas 3, which is what new environments get. `pip install -U skforecast` keeps pandas 2.3 if it is installed, but upgrades an older pandas to pandas 3 (`uv pip install -U` and `--upgrade-strategy eager` do it from pandas 2.3 too): to stay on pandas 2, use `pip install -U skforecast "pandas<3"`. Code written for numpy 1.x may need the changes of the [numpy 2.0 migration guide](https://numpy.org/doc/stable/numpy_2_0_migration_guide.html).

    + pandas 3: outputs use its default dtypes (`str` instead of `object` for text), and `tz_convert` drops calendar frequencies such as `'D'`, `'W'` or `'MS'`, so timezone-aware daily or weekly indexes need `freq='24h'` or `freq='168h'`. With <code>[ForecasterEquivalentDate]</code>, `offset=pd.offsets.Day(n)` on hourly timezone-aware data gives other predictions near a daylight saving time change, or a `ValueError` (`Cannot infer dst time` or `nonexistent time`): use `offset=24 * n`. See [pandas 2 and pandas 3](../faq/pandas-2-and-pandas-3.md).

    + Saved forecasters: those saved with pandas 3 with `joblib`, `pickle` or `cloudpickle` and a `DatetimeIndex` do not load with pandas 2 (save them with `backend='skops'` to load them with pandas 2.3), and those saved with pandas 2 with these backends and a named time zone need `pytz` to load with pandas 3. Forecasters saved with numpy 1.x still load. A <code>[ForecasterFoundation]</code> is saved without the weights that its adapter loads: the machine where it is loaded needs the backend and the weights in its cache, or a connection to download them. A model passed already loaded in `model` is not saved either: after loading, pass it again with `set_model` before predicting.

    + <code>[load_forecaster]</code>: with `backend='skops'`, `trusted=True` no longer trusts every type in the file, only those of a skforecast forecaster: pass your own functions and classes, or estimators of other libraries, in a list (`trusted=[...]`). `trusted` with another backend raises a `ValueError` (remove it), and `backend='skops'` requires skops 0.14 or later.

    + <code>[MoiraiAdapter]</code>: `pip install uni2ts` alone downgrades numpy, scipy and pandas. Install it as explained in the [foundation models guide](../user_guides/foundation-forecasting-models.ipynb).

    + Foundation model adapters: the class attribute `SUPPORTED_QUANTILES` is renamed to `supported_quantiles`.

    + <code>[TSICLAdapter]</code>: upgrade the backend with `pip install -U "tsicl>=0.3.0"` (it can downgrade numpy, pandas and numba). The forecasts change with the new backend, which also rounds the forecasts of integer series and clips at 0 those of non-negative series, and with the new default checkpoint, `tsicl-v2.ckpt`. It is downloaded on first use: with `allow_auto_download=False`, download it first or pass `checkpoint_version='tsicl-v1.ckpt'`.

    + <code>[ForecasterFoundation]</code>: predicting without the future values of an exogenous variable passed to `fit` issues a <code>[MissingExogWarning]</code>, with every model that uses exogenous variables. The predictions do not change. If the variable is not known in advance, declare it with `FoundationModel(..., past_only_exog=[...])`. A series whose last `context_length` observations are all NaN gets NaN predictions, with a <code>[MissingValuesWarning]</code>, instead of meaningless values or, with some models, an error for the whole call; if no series to predict has observed values, the prediction methods raise a `ValueError`.

    + <code>[ForecasterFoundation]</code> with exogenous variables: with Chronos-2 and Timestral, the predictions can change when a boolean variable has timestamps missing from the context or the forecast horizon, because it is passed as numbers (NaN in the missing timestamps) instead of as a non-numeric column. A variable that is numeric in the historical exog and text in the future `exog` of a series, or the other way round, raises a `ValueError`: give it the same type in both. ([#1596](https://github.com/skforecast/skforecast/pull/1596))

    + <code>[backtesting_foundation]</code> with `quantiles` returns a `pred` column and no longer adds `q_0.5`, with any model: code that renamed `q_0.5` to `pred`, or read it without requesting it, must use `pred` or pass `0.5` in `quantiles`. With TabICL or Nori (or TabPFN-TS with `point_estimate='mean'` or `'mode'`), its metrics and the `pred` column of `predict_interval` in <code>[ForecasterFoundation]</code> change, since they use the forecast of `predict`. ([#1598](https://github.com/skforecast/skforecast/pull/1598))

    + <code>[ForecasterFoundation]</code> with a model passed already loaded (`model`, or `pipeline` with Chronos-2 and `module` with Moirai-2): the forecaster and the searches predict with that model instead of the weights of `model_id`, so their results change. Pass it in `model`: `pipeline` and `module` are deprecated. ([#1601](https://github.com/skforecast/skforecast/pull/1601))

    + <code>[ForecasterRnn]</code>: each `fit` starts from the initial weights, so the results of repeated fits and of backtesting with refit change; use `warm_start=True` to keep chaining the fits. Forecasters saved with previous versions still predict, but must be created again to fit them, backtest them with `initial_train_size` or call `set_params`. ([#1515](https://github.com/skforecast/skforecast/pull/1515))

    + `n_jobs`: `n_jobs=0` raises a `ValueError` (use `n_jobs=-1`), and `n_jobs` in `kwargs_study_optimize` of the Bayesian searches is ignored with an `IgnoredArgumentWarning`, so those searches give other trials (now reproducible with `random_state`) and can take longer. ([#1513](https://github.com/skforecast/skforecast/pull/1513), [#1553](https://github.com/skforecast/skforecast/pull/1553))

    + <code>[bayesian_search_forecaster]</code> no longer accepts a <code>[ForecasterEquivalentDate]</code> (it raises a `TypeError`): use <code>[grid_search_equivalent_date]</code>. ([#1602](https://github.com/skforecast/skforecast/pull/1602))

    + Categorical features: a `Pipeline` ending in XGBoost or `HistGradientBoosting` no longer gets native categorical features (pass the estimator without the `Pipeline` to keep them); in <code>[ForecasterRecursiveMultiSeries]</code> with `categorical_features=None`, an exogenous variable of dtype `category` reaches the estimator as a numeric column (use `categorical_features='auto'` to keep it categorical); with CatBoost, backtesting and searches with refit change; and the grid and random searches with <code>[OneStepAheadFold]</code> of <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> with XGBoost or `HistGradientBoosting` give other metrics, and can select another candidate. Forecasters saved with a previous version keep their old configuration: create them again, and fit again those that gave wrong predictions (see **Changed** and **Fixed**). ([#1544](https://github.com/skforecast/skforecast/pull/1544), [#1546](https://github.com/skforecast/skforecast/pull/1546), [#1548](https://github.com/skforecast/skforecast/pull/1548), [#1614](https://github.com/skforecast/skforecast/pull/1614))

    + `set_lags` and `set_window_features` reset a fitted forecaster, as `set_params` does: call `fit` again before predicting. ([#1610](https://github.com/skforecast/skforecast/pull/1610))

    + <code>[backtesting_forecaster]</code>, <code>[backtesting_stats]</code> and their searches with a timezone-aware index: predicted dates that are not in the series are left out of the metrics with a `MissingValuesWarning`, so the metrics and the best candidate of a search can change. ([#1556](https://github.com/skforecast/skforecast/pull/1556))

    + <code>[reshape_series_wide_to_long]</code> infers the frequency when the index has none, so business-day data no longer gets rows of NaN on weekends; data with missing dates (for example, business days with a holiday) or fewer than 3 dates raises a `ValueError`. Set the frequency first, with `data.asfreq('D')`, or `'B'` for business days.

    + <code>[calculate_distance_from_holiday]</code> gives days instead of hours with some frequencies (`'SME'`, `'BQE'`, `'-1D'`...) and with a timezone-aware index without frequency in fixed UTC steps. With daily or coarser timezone-aware dates, the distances across the spring daylight saving time change are one day longer (they were one day short). ([#1505](https://github.com/skforecast/skforecast/pull/1505), [#1507](https://github.com/skforecast/skforecast/issues/1507), [#1554](https://github.com/skforecast/skforecast/pull/1554))

    + <code>[ForecasterRecursiveMultiSeries]</code> with series of `RangeIndex`: the prediction methods raise a `ValueError` when the index of `exog` starts before the first step predicted. Select the values from the first step: `exog.loc[first_step:]`.

    + <code>[Arima]</code> with automatic selection: mixing `None` with a tuple raises a `ValueError`. Replace `Arima(order=None, m=12)` with `Arima(order=None, seasonal_order=None, m=12)`, which also selects the seasonal differencing. With a given `order`, replace `seasonal_order=None` with `(0, 0, 0)` (the default) for a model without a seasonal component, or set `order=None` too to select both.

    + <code>[Arima]</code> with a given `order`: a `seasonal_order` other than `(0, 0, 0)` with `m=1` (the default) raises a `ValueError`. Set `m` to the seasonal period of the data, for example `Arima(order=(1, 0, 0), seasonal_order=(1, 0, 0), m=12)`, or use `seasonal_order=(0, 0, 0)` for a non-seasonal model. <code>[grid_search_stats]</code> and <code>[random_search_stats]</code> skip those candidates with a warning.


**Added**

+ Added pandas 3 compatibility (`pandas>=2.3, <4.0`). Predictions and metrics are the same with pandas 2.3 and 3, except in the cases described in the [pandas 2 and pandas 3](../faq/pandas-2-and-pandas-3.md) page; outputs use the default dtypes of the installed version. The backends of <code>[MoiraiAdapter]</code> and <code>[TabPFNAdapter]</code> (`gluonts`) still require pandas 2: installing them in an environment with pandas 3 downgrades it to pandas 2.3 (for Moirai, with the command of the [foundation models guide](../user_guides/foundation-forecasting-models.ipynb)). ([#1501](https://github.com/skforecast/skforecast/pull/1501))

+ New argument `warm_start` in <code>[ForecasterRnn]</code>. With `True`, each `fit` continues from the weights and the optimizer state of the previous fit, which can make the refits of backtesting faster when combined with an `EarlyStopping` callback. The default, `False`, starts each fit from the initial weights. ([#1515](https://github.com/skforecast/skforecast/pull/1515))

+ New <code>[Chronos3Adapter]</code> in the `foundation` module for **Amazon Chronos-3** (`'amazon/chronos-3-*'` ids, from 25M to 1.5B parameters). It accepts past-only, known-future and categorical exogenous variables, any quantile level and up to 32768 observations of context. By default the model rounds the forecasts of integer series and clips at 0 those of non-negative series (see `predict_kwargs`). It requires `pip install "chronos-forecasting>=3.0"`; Chronos-2 also works with earlier versions. ([#1613](https://github.com/skforecast/skforecast/pull/1613))

+ New <code>[TimeH2OAdapter]</code> in the `foundation` module for **H2O.ai TimeH2O** (`'h2oai/timeh2o-*'` ids). It accepts known-future numeric and categorical exogenous variables and any quantile level. The weights are gated on the Hugging Face Hub and released under a license that excludes commercial and production use, so loading them raises a <code>[LicenseWarning]</code>; the backend (`pip install "h2ofm>=0.43"`) requires Python >= 3.12. [User guide](../user_guides/foundation-forecasting-models.ipynb#h2oai-timeh2o) ([#1563](https://github.com/skforecast/skforecast/pull/1563))

+ New <code>[ChakraTSAdapter]</code> in the `foundation` module for **YHat Labs ChakraTS** (`'yhatlabs/ChakraTS-OS-10M'`). It accepts past-only, known-future and categorical exogenous variables and returns 21 quantile levels, from `0.01` to `0.99`, with no horizon limit. The weights are licensed under the [Chakra Non-Commercial Model License v1.0](https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md) for non-commercial purposes only, so loading them raises a <code>[LicenseWarning]</code>, and the backend (`pip install "yhatmodels>=0.1.3"`) asks once to accept the license with a yhatlabs.com account. Built with ChakraTS-OS by YHat Labs. Thanks to [shubham-forum](https://github.com/shubham-forum) for contributing this adapter. [User guide](../user_guides/foundation-forecasting-models.ipynb#yhat-labs-chakrats) ([#1560](https://github.com/skforecast/skforecast/issues/1560), [#1561](https://github.com/skforecast/skforecast/pull/1561), [#1581](https://github.com/skforecast/skforecast/pull/1581))

+ New <code>[CIprotoAdapter]</code> in the `foundation` module for **Continuous Intelligence ci-proto** (`'ContinuousIntelligence/ci-proto'`). It accepts past-only, known-future and categorical exogenous variables and returns the nine deciles, with no horizon limit. The default `context_length` is 16384; with a larger value, longer series are forecast with the long-context checkpoint of the model. The backend is installed with `pip install "continuousintelligence>=0.3.0"`. Thanks to [Benjamin-Walker](https://github.com/Benjamin-Walker) for contributing this adapter. [User guide](../user_guides/foundation-forecasting-models.ipynb#continuous-intelligence-ci-proto) ([#1532](https://github.com/skforecast/skforecast/pull/1532), [#1582](https://github.com/skforecast/skforecast/pull/1582))

+ New argument `past_only_exog` in <code>[FoundationModel]</code> to declare the exogenous variables whose future values are not known in advance. Only their history is used, also in <code>[backtesting_foundation]</code> and <code>[bayesian_search_foundation]</code>, where every fold gives the model the future values of the columns that are not declared. [User guide](../user_guides/foundation-forecasting-models.ipynb#exogenous-variables-not-known-in-advance) ([#1591](https://github.com/skforecast/skforecast/pull/1591))

+ The `model` argument of <code>[FoundationModel]</code> also accepts the location of the weights: a local folder or checkpoint file, or a Hugging Face repository `'owner/name'`, loaded on the first `predict` (for example, `FoundationModel("autogluon/chronos-2-small", model="./chronos2-ft")`). A saved forecaster keeps the location, not the weights. ([#1606](https://github.com/skforecast/skforecast/pull/1606))

+ New method `set_model` in <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> to replace the model passed in `model` (a loaded model, the location of the weights or `None`) keeping the parameters and the fit. A forecaster created with a loaded model is saved without it, with a <code>[SaveLoadSkforecastWarning]</code>: after loading, pass the model again with `set_model` before predicting. ([#1612](https://github.com/skforecast/skforecast/pull/1612))

+ New datasets in <code>[fetch_dataset]</code>: `europe_electricity_load`, hourly electricity load (MW) of Spain, Portugal, France, Italy and Germany from 2019 to 2025, with one column per country that flags its national public holidays; and `demo_multi_series` and `demo_multi_series_exog`, daily energy consumption of five buildings of the ASHRAE competition, of different lengths, and their exogenous variables, in long format. ([#1583](https://github.com/skforecast/skforecast/pull/1583))


**Changed**

*Performance*

+ `predict` with exogenous variables is faster when it is called many times, as in a backtesting without refit, with the same results: about 30% in <code>[ForecasterRecursive]</code>, 25% in <code>[ForecasterDirect]</code>, 12 to 16% in <code>[ForecasterRecursiveClassifier]</code> and 4 to 9% in <code>[ForecasterDirectMultiVariate]</code> and <code>[ForecasterRecursiveMultiSeries]</code>. <code>[check_predict_input]</code> now returns the index of the steps to predict when `exog` is passed (`None` otherwise). ([#1516](https://github.com/skforecast/skforecast/pull/1516))

+ Forecasters predict faster when `transformer_y` or `transformer_series` is a `StandardScaler` (the default of <code>[ForecasterDirectMultiVariate]</code>), which is now applied without the input validation of scikit-learn. Results are unchanged. With a linear model, a <code>[backtesting_forecaster]</code> of 1000 folds of one step is 2.2 times faster. ([#1519](https://github.com/skforecast/skforecast/pull/1519))

+ Performance improvements in `predict`, the prediction intervals and <code>[backtesting_forecaster_multiseries]</code> with <code>[ForecasterRecursiveMultiSeries]</code>, mostly with exogenous variables, and in `predict` of <code>[ForecasterDirectMultiVariate]</code>. Results are unchanged. ([#1530](https://github.com/skforecast/skforecast/pull/1530))

+ <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> with prediction intervals and out-of-sample residuals (`use_in_sample_residuals=False`) no longer predict over the training data in each fit, a result that was discarded. Results are unchanged, and the warnings about the bins of those fits no longer appear. With refit, the backtesting is up to about 10% faster, depending on the estimator and the size of the data. <code>[ForecasterRnn]</code> keeps that prediction. ([#1520](https://github.com/skforecast/skforecast/pull/1520))

+ `fit` of <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> is faster and uses less memory when `exog` has `bool`, nullable (`boolean`, `Int64`...) or pyarrow columns next to other numeric columns: about 4 times faster with a linear model and about 15% with LightGBM. Results are unchanged. ([#1542](https://github.com/skforecast/skforecast/pull/1542))

+ Series and exogenous variables in long format (a DataFrame with a MultiIndex) are converted to dictionaries faster, with the same results: 2 to 3 times for the series and 1.3 to 1.8 times for the exogenous variables. It applies to <code>[ForecasterRecursiveMultiSeries]</code>, <code>[backtesting_forecaster_multiseries]</code> and the hyperparameter searches of multiple series. ([#1512](https://github.com/skforecast/skforecast/pull/1512))

*Backtesting, hyperparameter search and parallelization*

+ <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code>, <code>[backtesting_stats]</code> and their hyperparameter searches serialize the forecaster once instead of once per fold, and start no more parallel processes than there are folds, also with an integer `n_jobs`. A large forecaster is written to a temporary file the processes share: if joblib cannot write to its temporary folder, the backtesting, which worked in 0.27.0, fails and the error explains how to solve it. Results are unchanged. ([#1503](https://github.com/skforecast/skforecast/pull/1503), [#1535](https://github.com/skforecast/skforecast/pull/1535))

+ With `n_jobs='auto'`, <code>[backtesting_forecaster]</code> without refit runs the folds in parallel when the estimator is a `HistGradientBoostingRegressor` or a `CatBoostRegressor` and the predictions take long enough. Results are unchanged. [User guide](../faq/parallelization-skforecast.ipynb) ([#1503](https://github.com/skforecast/skforecast/pull/1503), [#1538](https://github.com/skforecast/skforecast/pull/1538))

+ After a parallel backtesting on Linux, XGBoost models fitted in the same session are no longer up to 5 times slower. ([#1503](https://github.com/skforecast/skforecast/pull/1503))

+ `n_jobs=0`, which joblib does not allow, raises a `ValueError` in the backtesting functions, the hyperparameter searches (with <code>[OneStepAheadFold]</code>, `n_jobs` is ignored), <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code>; before, it used all the CPUs. ([#1513](https://github.com/skforecast/skforecast/pull/1513))

+ <code>[bayesian_search_forecaster]</code> no longer accepts a <code>[ForecasterEquivalentDate]</code>, which worked although it was not documented: it raises a `TypeError`. Use <code>[grid_search_equivalent_date]</code> to search its configuration. ([#1602](https://github.com/skforecast/skforecast/pull/1602))

*Categorical features*

+ Native categorical features are no longer configured when the estimator is a scikit-learn `Pipeline`, since its previous steps may transform the columns: they reach its last step with their ordinal encoding, as numeric columns. A `Pipeline` ending in XGBoost or `HistGradientBoosting` gives a different model; pass the estimator without it to keep them. Forecasters saved with a previous version keep the old configuration and must be created again. <code>[ForecasterRecursiveClassifier]</code> with `features_encoding='categorical'` and a `Pipeline` raises a `ValueError`. ([#1544](https://github.com/skforecast/skforecast/pull/1544))

+ In <code>[ForecasterRecursiveMultiSeries]</code>, an exogenous variable of dtype `category` that is not included in `categorical_features` (`None`, or a list without it) is passed to the estimator with its values, not with its category codes, and `fit` issues a `DataTypeWarning`. If it is left out of a list and its categories are not numbers, `fit` raises a `TypeError` that names the column. `create_train_X_y` and `create_predict_X` return it with its values too, as a float column. [User guide](../user_guides/categorical-features.ipynb) ([#1548](https://github.com/skforecast/skforecast/pull/1548))

*Dependencies and pandas 3*

+ Removed support for Python 3.10, which reached its end of life in October 2026: skforecast now requires Python 3.11 or later. With Python 3.10, pip keeps installing skforecast 0.27.0. ([#1496](https://github.com/skforecast/skforecast/pull/1496))

+ The minimum supported versions of numpy and pandas are now 2.0 and 2.3 (previously 1.26.1 and 2.2), and the other minimums rise to versions that work with numpy 2: scipy 1.13, numba 0.60, statsmodels 0.14.6 and matplotlib 3.8.4. Installing skforecast 0.28.0 upgrades these libraries if they are older; to keep numpy 1.x or pandas 2.2, pin `skforecast<0.28`. ([#1500](https://github.com/skforecast/skforecast/pull/1500))

+ `uni2ts`, the backend of <code>[MoiraiAdapter]</code>, declares numpy 1.26 and scipy 1.11, which skforecast no longer supports, but works with numpy 2: the [foundation models guide](../user_guides/foundation-forecasting-models.ipynb) and the `ImportError` raised when it is missing explain how to install it. ([#1500](https://github.com/skforecast/skforecast/pull/1500))

+ With pandas 3, the error raised when a timezone-aware index has no frequency explains how to keep it: `tz_convert` now drops calendar frequencies such as `'D'` or `'MS'`, and `freq='24h'` (daily) or `freq='168h'` (weekly) keep the same dates. ([#1497](https://github.com/skforecast/skforecast/pull/1497))

+ When <code>[load_forecaster]</code> fails with pandas 2, the error notes that a forecaster saved with pandas 3 can only be loaded with pandas 3, or with pandas 2.3 if it was saved with `backend='skops'`. With pandas 3, a forecaster saved with pandas 2 with `joblib`, `pickle` or `cloudpickle` and a named time zone (for example, `'Europe/Madrid'`) needs `pytz`, which pandas 3 does not install: the `ModuleNotFoundError` notes it. ([#1497](https://github.com/skforecast/skforecast/pull/1497), [#1536](https://github.com/skforecast/skforecast/pull/1536))

+ The error raised by <code>[PopulationDriftDetector]</code> when `chunk_size` is not a valid pandas frequency shows the value and the error of pandas, which names the alias to use when the one given was removed (with pandas 3, `'ME'` instead of `'M'`). ([#1510](https://github.com/skforecast/skforecast/pull/1510))

*Save and load*

+ With `backend='skops'`, `trusted=True` in <code>[load_forecaster]</code> trusts the types of a skforecast forecaster (skforecast, pandas and numpy types and the estimators of scikit-learn, LightGBM, XGBoost and CatBoost) instead of every type in the file. Other types, such as a custom `weight_func` or an estimator of another library, are passed in a list, `trusted=[...]`, which is added to them. [User guide](../user_guides/save-load-forecaster.ipynb#skops-backend) ([#1569](https://github.com/skforecast/skforecast/pull/1569), [#1580](https://github.com/skforecast/skforecast/pull/1580))

+ <code>[load_forecaster]</code> raises a `TypeError` when the file does not contain a skforecast forecaster, and a `ValueError` when `trusted` is passed with a backend other than `'skops'` (it was ignored) or when a `.skops` file contains values that <code>[save_forecaster]</code> does not write. `backend='skops'` requires skops 0.14 or later. ([#1569](https://github.com/skforecast/skforecast/pull/1569))

+ <code>[save_forecaster]</code> and <code>[load_forecaster]</code> are imported from `skforecast.utils`, as the documentation shows: `from skforecast.utils.utils import save_forecaster` no longer works. `skforecast.utils` also stops exposing the names that its code imports from other modules and libraries (`np`, `pd`, `Pipeline`...); the warning classes, such as `MissingValuesWarning`, are imported from `skforecast.exceptions`. ([#1573](https://github.com/skforecast/skforecast/pull/1573))

*Foundation models*

+ The class attribute `SUPPORTED_QUANTILES` of the foundation model adapters (<code>[ChronosAdapter]</code>, <code>[TimesFM25Adapter]</code>, <code>[MoiraiAdapter]</code>...) is renamed to `supported_quantiles`, in lowercase like the other capability attributes (`allow_exog`, `max_series_per_call`...). It is also available as `supported_quantiles` in the output of <code>[get_model_info]</code>.

+ <code>[TSICLAdapter]</code> requires `tsicl>=0.3.0` (an `ImportError` gives the upgrade command): older versions dropped, without a warning, the future exogenous variables when series of different lengths were forecast together. The default checkpoint is now `tsicl-v2.ckpt`, as in `tsicl` (a new download of about 354 MB), which reads up to 8192 observations and uses past-only covariates, so the forecasts of TS-ICL change. `device='auto'` no longer selects MPS, which is experimental in `tsicl`. ([#1589](https://github.com/skforecast/skforecast/pull/1589))

+ <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> issue a <code>[MissingExogWarning]</code> when an exogenous variable of the context has no future values in `predict` and is not declared in `past_only_exog`, since they may have been forgotten. It replaces the <code>[IgnoredArgumentWarning]</code> of the models that ignore such variables (TabICL, TabPFN-TS, T0, Nori, TimeH2O); the other models gave no warning. Predictions are unchanged. ([#1591](https://github.com/skforecast/skforecast/pull/1591))

+ <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> raise a `ValueError` in `predict`, `predict_interval` and `predict_quantiles` when an exogenous variable is numeric (or boolean) in the historical exog and text in the future `exog` of the same series, or the other way round. Before, depending on the model, the call failed with an unrelated error or returned predictions that ignored the variable, without a warning. Give the variable the same type in both. ([#1596](https://github.com/skforecast/skforecast/pull/1596))

+ Changing `context_length`, `max_horizon` or `forecast_config_kwargs` of <code>[TimesFM25Adapter]</code>, as in each trial of <code>[bayesian_search_foundation]</code>, recompiles the loaded model instead of loading the weights again, and changing `context_length` of <code>[MoiraiAdapter]</code> no longer loads them again either. Results are unchanged, a search over `context_length` is faster, and the discarded copies of the weights no longer accumulate in memory. ([#1597](https://github.com/skforecast/skforecast/pull/1597), [#1601](https://github.com/skforecast/skforecast/pull/1601))

+ <code>[backtesting_foundation]</code> with `quantiles` returns a `pred` column, with the forecast of `predict`, before the `q_<level>` columns, and computes the metrics with it. The 0.5 quantile is no longer added when it is missing, so a single level gives no interval metrics (`coverage`, `interval_width`), and an empty list raises a `ValueError`. ([#1598](https://github.com/skforecast/skforecast/pull/1598))

+ The model already loaded by the user (for example a fine-tuned model) is passed in the `model` argument of <code>[FoundationModel]</code>, the same with every adapter: `pipeline` of <code>[ChronosAdapter]</code> and `module` of <code>[MoiraiAdapter]</code> are deprecated (`FutureWarning`) and will be removed in 0.30.0. `set_params` warns with an <code>[IgnoredArgumentWarning]</code> when a parameter that reloads the model discards it, and <code>[FoundationModel]</code> sets its PyTorch module (the object or its `model` attribute) to evaluation mode before predicting. ([#1601](https://github.com/skforecast/skforecast/pull/1601))

*Datasets*

+ The `m5` dataset of <code>[fetch_dataset]</code> now includes the 28 days of the official test period of the competition (d_1942 to d_1969, up to 2016-06-19). It is built from the data published by the organizers, sorted by date and with `int8` SNAP columns, and hosted on Hugging Face, so every version of skforecast reads the new file. ([#1547](https://github.com/skforecast/skforecast/pull/1547))

+ The panels of <code>[show_datasets_info]</code>, <code>[fetch_dataset]</code>, <code>[load_demo_dataset]</code> and the out-of-range summary of <code>[RangeDriftDetector]</code> are 88 characters wide, like the skforecast warnings, and the URL of each dataset is a clickable link. ([#1493](https://github.com/skforecast/skforecast/pull/1493))

*Statistical models*

+ <code>[Arima]</code> with automatic selection accepts only its two forms: `order=None` alone (non-seasonal, `m=1`) and `order=None, seasonal_order=None` (seasonal, with `m`). Mixing `None` with a tuple raises a `ValueError`: the tuple was not respected (`Arima(order=(3, 0, 2), seasonal_order=None)` selected `p` and `q` anyway, and `Arima(order=None, m=12)` selected seasonal terms without seasonal differencing). ([#1550](https://github.com/skforecast/skforecast/pull/1550))

+ <code>[Arima]</code> with a given `order` raises a `ValueError` when `seasonal_order` is not `(0, 0, 0)` and `m=1` (the default), as statsmodels does: a seasonal term of period 1 is not seasonal (`seasonal_order=(0, 1, 0)` fitted one more non-seasonal difference, and with `p` and `P` the two AR coefficients were not identified). ([#1605](https://github.com/skforecast/skforecast/pull/1605))

*Documentation*

+ New page [pandas 2 and pandas 3](../faq/pandas-2-and-pandas-3.md) in the FAQ with the differences that pandas 3 brings to skforecast (text dtype, dates in microseconds, time zones, read-only arrays, saving forecasters) and how to write code that works with both versions. ([#1510](https://github.com/skforecast/skforecast/pull/1510))

+ New page [Which forecaster should I use?](../quick-start/choose-a-forecaster.md) in the Quick start. A few questions about the data (a number or a category, one series or several, all of them or one using the others, its frequency, whether any variable is known in advance and whether a pre-trained model can be used) give the forecasters to compare first, the baseline and a script that runs as it is. The page also lists every forecaster with when to use it, and what to try after the first comparison. Its rules come from a study on 26 public datasets. ([#1550](https://github.com/skforecast/skforecast/pull/1550))

+ New page [How forecasters create the training matrices](../faq/how-forecasters-create-training-matrices.md) in the FAQ: how each forecaster builds `X_train` and `y_train` from the lags, window features, exogenous variables and calendar features, what the estimator receives (numpy array or DataFrame) and how it handles missing values and categorical features. ([#1549](https://github.com/skforecast/skforecast/pull/1549))

+ New page [MASE and RMSSE: scaled error metrics](../faq/mase-rmsse-scaled-error-metrics.ipynb) in the FAQ: the formulas, a step by step calculation, how to read their values in backtesting against a baseline and when to use each one. ([#1594](https://github.com/skforecast/skforecast/pull/1594))

+ Revised the [Introduction to forecasting](../introduction-forecasting/introduction-forecasting.md) page and the first sections of the [Backtesting](../user_guides/backtesting.ipynb) user guide: exogenous variables are explained before the model families, the backtesting strategies use the standard terms (expanding window, rolling origin) and a new comparison of the cost and the error of the refit strategies on two series, and the images have alternative text. ([#1577](https://github.com/skforecast/skforecast/pull/1577))

+ Four new animations explain how a time series becomes a training table of lags, recursive and direct multi-step forecasting, and exogenous variables. They replace the old diagrams and GIFs of the [Introduction to forecasting](../introduction-forecasting/introduction-forecasting.md) page, which is shorter and links each section to its user guide, and of the user guides of [recursive](../user_guides/autoregressive-forecaster.ipynb) and [direct](../user_guides/direct-multi-step-forecasting.ipynb) forecasting and [exogenous variables](../user_guides/exogenous-variables.ipynb). ([#1584](https://github.com/skforecast/skforecast/pull/1584))

+ Removed the FAQ page *Profiling skforecast*, an outdated profiling example run with skforecast 0.26.0. The speed of the main methods across versions is in [Benchmarking skforecast](../faq/skforecast-benchmark.ipynb). ([#1557](https://github.com/skforecast/skforecast/pull/1557))

+ The [API reference of `utils`](../api/utils.md) documents every function with the path it is imported from, `skforecast.utils.<name>`, so the anchors of the page change (for example, `#skforecast.utils.utils.check_y` is now `#skforecast.utils.check_y`). Links to the old anchors open the page at the top. ([#1574](https://github.com/skforecast/skforecast/pull/1574))


**Fixed**

*Forecasters and exogenous variables*

+ Transformers that modify their input, such as `StandardScaler(copy=False)` (also inside a `Pipeline` or `ColumnTransformer`) or a `FunctionTransformer` with an in-place function, modified the user's `y`, `series` and `exog`, and `y_true`/`y_pred` in `set_out_sample_residuals`: two `predict` calls with the same `exog` differed, and backtesting with refit and one-step-ahead searches returned wrong metrics. An identity `FunctionTransformer` as `transformer_exog` with `categorical_features` made the second `predict` fail. ([#1504](https://github.com/skforecast/skforecast/pull/1504))

+ `set_lags` and `set_window_features` of <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> left a fitted forecaster as fitted: when the number of predictors did not change, `predict` could apply the model trained with the previous lags or window features, without a warning. The forecaster is now reset, as with `set_params`, and `predict` raises a `NotFittedError` until `fit` is called again. ([#1610](https://github.com/skforecast/skforecast/pull/1610))

+ `predict` of <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> raised `TypeError: ufunc 'isnan' not supported` when `exog` had a `bool`, nullable (`boolean`, `Int64`...) or pyarrow column next to other columns, with a `HistGradientBoostingRegressor` and a categorical column, or with a `HistGradientBoostingClassifier`. Forecasters fitted with a previous version must be fitted again. ([#1542](https://github.com/skforecast/skforecast/pull/1542))

+ Fixed two issues with missing values in `exog` in <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code> and the prediction methods of <code>[ForecasterRecursiveMultiSeries]</code>. A `pd.NA` in a nullable or pyarrow column next to other columns raised a `TypeError` in `fit` and `predict`. A missing value in an integer `category` column not included in `categorical_features`, next to integer columns, reached the estimator as a very large negative number. Both are now NaN, as in a float column. ([#1542](https://github.com/skforecast/skforecast/pull/1542))

+ The prediction methods of <code>[ForecasterRecursiveMultiSeries]</code> with series of `RangeIndex` accepted an `exog` whose index had been reset (it starts at 0 instead of at the first step predicted) and, when it had enough rows, used the values of other steps without any warning. An `exog` with a `RangeIndex` that starts before the first step predicted now raises a `ValueError` that explains how to select its values or set its index. ([#1540](https://github.com/skforecast/skforecast/pull/1540))

+ <code>[ForecasterRecursiveMultiSeries]</code> raised a `TypeError` when a text exogenous variable had different text dtypes in different series, such as `string` and `object`, or, with pandas 3, `str` and `object` (a column with all values missing is `object`). ([#1497](https://github.com/skforecast/skforecast/pull/1497))

+ The prediction methods of <code>[ForecasterDirectMultiVariate]</code> raised `TypeError: bad operand type for unary -: 'NoneType'` when `lags` was a dict with `None` for a series and `window_features` were used, and the hyperparameter searches discarded those candidates with a warning. ([#1608](https://github.com/skforecast/skforecast/pull/1608))

*Categorical features*

+ <code>[ForecasterRecursiveMultiSeries]</code> gave wrong predictions, without a warning, with LightGBM, XGBoost or CatBoost when an exogenous variable of dtype `category` was not included in `categorical_features` (`None`, or a list without it) and its values were not its codes (for example, 10, 20, 30): the estimator was fitted with the codes and predicted with the values. Searches with <code>[OneStepAheadFold]</code> did not show it. ([#1548](https://github.com/skforecast/skforecast/pull/1548))

+ <code>[grid_search_forecaster]</code>, <code>[random_search_forecaster]</code> and their multiseries versions with <code>[OneStepAheadFold]</code> evaluated the candidates of <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> with XGBoost or `HistGradientBoosting` as if the categorical exogenous variables were numeric, without a warning, so the metrics and the best candidate were not those of the model fitted with `return_best=True`. The Bayesian searches were not affected. ([#1614](https://github.com/skforecast/skforecast/pull/1614))

+ With a CatBoost estimator and categorical features, fitting again a fitted <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveMultiSeries]</code> or <code>[ForecasterRecursiveClassifier]</code> gave a model different from that of a new forecaster, and a backtesting or hyperparameter search with refit and more than one job (the choice of `n_jobs='auto'`) could run forever. It is a bug of CatBoost: the forecasters now fit an unfitted clone of every CatBoost estimator, so the metrics of these backtestings change and `forecaster.estimator` is a new object after each refit. ([#1546](https://github.com/skforecast/skforecast/pull/1546))

+ `fit` of <code>[ForecasterRecursiveMultiSeries]</code> with a CatBoost estimator raised a `TypeError` when `cat_features` was given by name in `fit_kwargs`, and a `CatBoostError` when an exogenous variable of dtype `category` was not included in `categorical_features` (`None`, or a list without it) nor in `cat_features`. Names are now accepted and that column is passed with its values. A `cat_features` column given in `fit_kwargs` with non-integer values was truncated to integers; it now raises a `TypeError` that names it. ([#1548](https://github.com/skforecast/skforecast/pull/1548))

+ With a CatBoost model inside a wrapper that passes it the data without a copy, such as `TransformedTargetRegressor` or a `Pipeline` without a transformer that copies, `predict` and the bootstrapping methods (`predict_bootstrapping`, `predict_interval`...) of <code>[ForecasterRecursiveMultiSeries]</code>, and the bootstrapping methods of <code>[ForecasterRecursive]</code>, raised `ValueError: assignment destination is read-only` (since version 0.24.0). ([#1551](https://github.com/skforecast/skforecast/pull/1551))

+ `fit` raised `ValueError: Pipeline.fit does not accept the categorical_feature parameter` (`cat_features` with CatBoost) when the estimator was a scikit-learn `Pipeline` that ends in a LightGBM or CatBoost model and there were categorical features: categorical exogenous variables, `encoding='ordinal_category'` in <code>[ForecasterRecursiveMultiSeries]</code> or the lags of <code>[ForecasterRecursiveClassifier]</code>. With XGBoost after a scaler, it raised an `XGBoostError`. These pipelines now receive the categorical features with their ordinal encoding (see **Changed**). ([#1544](https://github.com/skforecast/skforecast/pull/1544))

*Backtesting, hyperparameter search and parallelization*

+ <code>[backtesting_forecaster]</code>, <code>[backtesting_stats]</code> and their hyperparameter searches took the last value of the series as the true value of a predicted date that is not in the series (possible with a timezone-aware index when a fold crosses a daylight saving time change), so the metrics were wrong without a warning. Those dates now get NaN in `y_true` and `step` and are left out of the metrics, with a `MissingValuesWarning`. `step` was also wrong in <code>[backtesting_forecaster_multiseries]</code> and <code>[backtesting_foundation]</code>. ([#1556](https://github.com/skforecast/skforecast/pull/1556))

+ With a joblib backend that runs the tasks in threads (`joblib.parallel_config(backend="threading")`) and `n_jobs` other than 1, the folds of <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code> and <code>[backtesting_stats]</code> shared the same forecaster, which could give wrong predictions or raise errors (for example, `NotFittedError` with an <code>[Arima]</code>). Each fold now works on its own copy, so a forecaster that cannot be pickled raises an error with that backend: use `n_jobs=1`. ([#1503](https://github.com/skforecast/skforecast/pull/1503))

+ <code>[bayesian_search_forecaster]</code>, <code>[bayesian_search_forecaster_multiseries]</code> and <code>[bayesian_search_foundation]</code> could evaluate a trial with the parameters or lags of another one when Optuna ran the trials in threads (`n_jobs` in `kwargs_study_optimize`), so a trial was reported with the metric of another. That `n_jobs` is now ignored with an `IgnoredArgumentWarning` and the trials are evaluated one at a time; the `n_jobs` of the searches still runs the folds of each trial in parallel. ([#1553](https://github.com/skforecast/skforecast/pull/1553))

+ Fixed three issues with `n_jobs` in backtesting, hyperparameter search, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code>: a negative value other than `-1` used all the CPUs (now `-2` uses all but one, as in joblib); with an integer `n_jobs`, `refit=0` ran the folds in one process with a warning about intermittent refit (now in parallel, as `refit=False`); and with <code>[TimeSeriesFold]</code>, a value that is not an integer or `'auto'` made every candidate fail (now a `TypeError` is raised first). ([#1513](https://github.com/skforecast/skforecast/pull/1513))

+ Hyperparameter searches with <code>[OneStepAheadFold]</code> and <code>[ForecasterRecursiveMultiSeries]</code> with `encoding='onehot'` and integer series names raised a `FutureWarning` of pandas about downcasting. ([#1497](https://github.com/skforecast/skforecast/pull/1497))

+ <code>[grid_search_forecaster]</code>, <code>[random_search_forecaster]</code>, <code>[bayesian_search_forecaster]</code> and their multi-series versions did not check the forecaster: with one they do not support, they returned empty results with a `RuntimeWarning`, or a confusing error. They now raise a `TypeError`, and every function of <code>[model_selection]</code> names the one to use with that forecaster. ([#1602](https://github.com/skforecast/skforecast/pull/1602))

*Dates and frequencies*

+ <code>[reshape_series_wide_to_long]</code> assumed a daily frequency when the index had none: hourly data lost rows and monthly data gained daily rows of NaN (also in the `'long'` outputs of <code>[TimeSeriesSplitter]</code> with a dict of series that cover different dates). The frequency is now inferred from the dates and, if it cannot be inferred, a `ValueError` is raised: set it first with `data.asfreq('D')`, or `'B'` for business days. The index of the input DataFrame is no longer renamed. ([#1497](https://github.com/skforecast/skforecast/pull/1497), [#1534](https://github.com/skforecast/skforecast/pull/1534), [#1539](https://github.com/skforecast/skforecast/pull/1539))

+ The `'long'` and `'long_multi_index'` outputs of <code>[TimeSeriesSplitter]</code> lost the values of a series whose dates were shifted from those of the others (for example, daily series at 00:00 and at 06:00) and, in some splits of hourly series with a time zone and a gap between them, almost all the values. Series with shifted dates now keep their own dates, as in the `'dict'` output, which is the one to use to pass them to a forecaster. ([#1534](https://github.com/skforecast/skforecast/pull/1534))

+ Fixed several issues in <code>[calculate_distance_from_holiday]</code>. The distances were in hours instead of days with semi-monthly, business quarterly or yearly, week of month, 52-53 week or descending daily frequencies (`'SME'`, `'BQE'`, `'-1D'`...), and with timezone-aware dates without frequency in fixed UTC steps. With daily or coarser timezone-aware dates, they were one day short across the spring daylight saving change. An index without frequency and fewer than three dates raised a `ValueError` instead of a warning. ([#1505](https://github.com/skforecast/skforecast/pull/1505), [#1507](https://github.com/skforecast/skforecast/issues/1507), [#1554](https://github.com/skforecast/skforecast/pull/1554))

+ <code>[expand_index]</code> returned dates one day early with a monthly timezone-aware index without frequency that advances in fixed UTC steps west of UTC (dates at UTC midnight converted to, for example, `'America/New_York'`), and raised a `ValueError` with quarterly or weekly ones. The frequency is now inferred on the UTC dates. ([#1497](https://github.com/skforecast/skforecast/pull/1497))

+ The `split` method of <code>[TimeSeriesFold]</code> and <code>[OneStepAheadFold]</code> raised a `TypeError` instead of the `ValueError` that lists the frequencies when the series of a dict had frequencies that cannot be compared, such as `'D'` and `'MS'`, or a DatetimeIndex and a RangeIndex. ([#1497](https://github.com/skforecast/skforecast/pull/1497))

*ForecasterRecursiveClassifier*

+ <code>[backtesting_forecaster]</code> with a <code>[ForecasterRecursiveClassifier]</code> and refit chose the predicted class with the classes of the forecaster of the main process, not those of the model of each fold: when the classes of the training set changed between folds, a fold could predict in every step a class unknown to its model, or never predict one. The hyperparameter searches were also affected. A class unknown to the model of a fold now has probability 0 instead of NaN. ([#1511](https://github.com/skforecast/skforecast/pull/1511))

+ Fixed two issues in <code>[ForecasterRecursiveClassifier]</code> when a class of `y` only appeared in its first `window_size` values: `predict_proba` raised `ValueError: could not broadcast input array` (also in <code>[backtesting_forecaster]</code> with refit and `fixed_train_size=True`), and `get_feature_importances` with an estimator that has `coef_` (for example, `LogisticRegression`) raised `ValueError: Length of values does not match length of index` in that case and with a binary estimator. That class now has probability 0, and a binary classifier gets one row, the positive class. ([#1514](https://github.com/skforecast/skforecast/pull/1514))

*ForecasterRnn*

+ Fixed two issues in <code>[ForecasterRnn]</code>. Each `fit` continued training from the weights and the optimizer state of the previous one, so the refits of <code>[backtesting_forecaster_multiseries]</code> depended on the previous folds and a forecaster fitted with the whole series before backtesting gave optimistic metrics: each fit now starts from the initial weights (see `warm_start`). And `set_params` always raised `TypeError: Cannot clone object`, so hyperparameter searches with a `param_grid` returned no results. ([#1515](https://github.com/skforecast/skforecast/pull/1515))

*Probabilistic forecasting*

+ Fixed two issues in <code>[ConformalIntervalCalibrator]</code>. `fit` learned NaN correction factors, without a warning, for a series with a missing true value or bound (for example, a gap in the backtesting predictions), so `transform` returned all its intervals as NaN, and `fit_coverage_` counted those rows as outside the interval: they are now left out, and series without any complete row raise a `ValueError`. And `transform` truncated the calibrated bounds to integers when the bounds had an integer dtype. ([#1571](https://github.com/skforecast/skforecast/pull/1571))

+ The bootstrapping methods (`predict_bootstrapping`, `predict_interval`...) of <code>[ForecasterRecursive]</code> and <code>[ForecasterRecursiveMultiSeries]</code> passed the `transform` method of the window features a window that grew with each step. Custom classes that do not keep only the last values of their input gave wrong predictions without a warning; <code>[RollingFeatures]</code> was not affected. [User guide](../user_guides/window-features-and-custom-features.ipynb#create-your-custom-window-features) ([#1609](https://github.com/skforecast/skforecast/pull/1609))

*Save and load*

+ When <code>[save_forecaster]</code> failed (for example, with an object that cannot be serialized), it left a partial file that could not be loaded and overwrote the file saved before with the same name. The forecaster is now written to a temporary file that replaces the previous one only once it is complete. ([#1603](https://github.com/skforecast/skforecast/pull/1603))

*Foundation models*

+ The `ImportError` of <code>[TabICLAdapter]</code> when `tabicl` is not installed suggested `pip install tabicl[forecast]`, which fails in zsh (the default shell of macOS). The package is now quoted: `pip install "tabicl[forecast]"`. ([#1588](https://github.com/skforecast/skforecast/pull/1588))

+ <code>[TSICLAdapter]</code> with `device='cpu'` on a machine with CUDA ran the model in bfloat16 on the CPU with `tsicl` 0.3.0, about 5 times slower and with different forecasts than on a machine without CUDA. The model is now loaded in float32 when the device is not CUDA. ([#1589](https://github.com/skforecast/skforecast/pull/1589))

+ <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> sent to the model, without a warning, the series whose context had no observed value (the last `context_length` observations all NaN): depending on the model, their predictions were meaningless or the whole call failed. Those series are no longer sent: their predictions are NaN and a <code>[MissingValuesWarning]</code> names them, the other series are predicted as usual, and a `ValueError` is raised if no series to predict has observed values. <code>[backtesting_foundation]</code> already left them out. ([#1595](https://github.com/skforecast/skforecast/pull/1595))

+ Fixed an issue in <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> where a boolean exogenous variable with timestamps missing from the context or the forecast horizon reached the model as a non-numeric column. TimesFM 3.0, TS-ICL, TiRex-2, T0 and Nori raised a `ValueError` about non-numeric covariates, also in <code>[backtesting_foundation]</code> when a series ended inside a test window. The variable is now passed as numbers, with NaN in the missing timestamps. ([#1596](https://github.com/skforecast/skforecast/pull/1596))

+ `predict_interval` of <code>[ForecasterFoundation]</code> and <code>[backtesting_foundation]</code> with `quantiles` used the 0.5 quantile as the point forecast instead of the forecast of `predict` (the mean by default with TabICL and Nori, and with TabPFN-TS when `point_estimate` is `'mean'` or `'mode'`), so the metrics of the backtesting changed when `quantiles` was passed. ([#1598](https://github.com/skforecast/skforecast/pull/1598))

+ <code>[TabICLAdapter]</code> and <code>[TabPFNAdapter]</code> raised `ValueError: Quantiles must be a list of floats` when the quantile levels were integers (`[0, 0.5, 1]`) or numpy `float32` values. The levels are now sent to every model as Python floats; the output columns keep the names of the levels as given. ([#1600](https://github.com/skforecast/skforecast/pull/1600))

+ <code>[FoundationModel]</code> and <code>[get_model_info]</code> accepted Hugging Face repositories that share the prefix of an adapter but cannot be loaded by it (`Synthefy/Nori-Causal`, the ONNX exports of T0, `google/timesfm-2.5-200m-flax`...), which failed later when downloading the weights. They now raise a `ValueError` with the reason when the model is created. ([#1600](https://github.com/skforecast/skforecast/pull/1600))

+ <code>[ForecasterFoundation]</code> and <code>[bayesian_search_foundation]</code> discarded, without a warning, the model passed already loaded to <code>[FoundationModel]</code> (for example a fine-tuned model) and predicted with the weights of `model_id`. Their copies now share that model, without copying its weights, and two estimators sharing a TimesFM 2.5 model no longer use each other's compilation. ([#1601](https://github.com/skforecast/skforecast/pull/1601))

+ <code>[ForecasterFoundation]</code> saved after `predict` stored the weights that the adapter had loaded (hundreds of MB, up to 1.3 GB), and saving failed with TimesFM 2.5 and T0, as did `copy.deepcopy` with T0. These weights are no longer saved nor copied: they are loaded again on the first `predict` after loading. A model passed in `model` is not saved either, and `copy.deepcopy` shares it: after loading, pass it again with `set_model`. ([#1603](https://github.com/skforecast/skforecast/pull/1603), [#1612](https://github.com/skforecast/skforecast/pull/1612))

*Display in notebooks and console*

+ The HTML representation shown in notebooks of the forecasters, the drift detectors, <code>[RollingFeatures]</code>, <code>[TimeSeriesFold]</code> and the other objects that have one did not display the values that look like an HTML tag, because the browser read them as such: for example, a series named `sales <units>` or a transformer like `FunctionTransformer(func=np.log1p)`, whose function is shown as `<ufunc 'log1p'>`. They are now shown as text. ([#1565](https://github.com/skforecast/skforecast/pull/1565))

+ `predict` of <code>[RangeDriftDetector]</code> with `verbose=True` raised a `MarkupError` when the name of a series or of an exogenous variable, or a categorical value, had text between square brackets such as `[/kg]`. Control characters in a name are now shown escaped (for example, `\x1b`) when a forecaster or a skforecast warning is printed. ([#1565](https://github.com/skforecast/skforecast/pull/1565))

*Plots*

+ Fixed two issues in <code>[backtesting_gif_creator]</code>: the test window of each fold was drawn one step short, so it was not visible with `steps=1`, and the returned path did not exist when `filename` had no `.gif` extension. ([#1572](https://github.com/skforecast/skforecast/pull/1572))

*Input validation*

+ NumPy integers and floats, such as `np.int64` or `np.float32`, are now accepted where a Python `int` or `float` was required: `y_true` of <code>[crps_from_predictions]</code> and <code>[crps_from_quantiles]</code>, `alpha` of <code>[winkler_score]</code>, a float `interval` of `predict_interval` and of the backtesting functions, and `steps` of <code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code> and <code>[create_and_compile_model]</code>. They raised a `TypeError` or a `ValueError`. Thanks to [miraclechukwuma](https://github.com/miraclechukwuma) for this contribution. ([#1579](https://github.com/skforecast/skforecast/issues/1579), [#1617](https://github.com/skforecast/skforecast/pull/1617), [#1619](https://github.com/skforecast/skforecast/pull/1619))


## 0.27.0 <small>Nov 11, 2026</small> { id="0.27.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> The four backtesting functions return the step of the forecast horizon (`step`) and the true value (`y_true`) of each prediction, and their metrics add the number of points evaluated (`n_evaluated`) and, with a prediction interval, its empirical `coverage` and mean `interval_width`. Hyperparameter searches report `n_evaluated` per candidate and, with machine learning forecasters, warn when the candidates are not evaluated on comparable points. [User guide](../user_guides/backtesting.ipynb#error-and-coverage-by-forecast-horizon) ([#1409](https://github.com/skforecast/skforecast/issues/1409), [#1420](https://github.com/skforecast/skforecast/pull/1420), [#1437](https://github.com/skforecast/skforecast/pull/1437), [#1447](https://github.com/skforecast/skforecast/pull/1447), [#1452](https://github.com/skforecast/skforecast/pull/1452), [#1456](https://github.com/skforecast/skforecast/pull/1456))

+ <span class="badge text-bg-feature">Feature</span> New <code>[TimestralAdapter]</code> and <code>[TiRex2Adapter]</code> add support for **Mistral AI Timestral** (`'mistralai/Timestral-*'` ids), with past-only, known-future and categorical exogenous variables, and **NX-AI TiRex-2** (`'NX-AI/TiRex-2'`), with past-only and known-future exogenous variables. [User guide](../user_guides/foundation-forecasting-models.ipynb#other-foundation-models) ([#1454](https://github.com/skforecast/skforecast/pull/1454), [#1459](https://github.com/skforecast/skforecast/pull/1459), [#1341](https://github.com/skforecast/skforecast/pull/1341), [#1463](https://github.com/skforecast/skforecast/pull/1463))

+ <span class="badge text-bg-enhancement">Enhancement</span> Backtesting and hyperparameter search are faster with `n_jobs='auto'`: the folds run sequentially when the parallel workers would take longer to start than the work they share (a backtesting of a few seconds was up to 20 times slower than with `n_jobs=1`), and backtesting a <code>[ForecasterDirect]</code> with `refit=True` is 5 to 7 times faster. Results are unchanged. [User guide](../faq/parallelization-skforecast.ipynb) ([#1460](https://github.com/skforecast/skforecast/pull/1460), [#1462](https://github.com/skforecast/skforecast/pull/1462), [#1475](https://github.com/skforecast/skforecast/pull/1475), [#1477](https://github.com/skforecast/skforecast/pull/1477))

+ <span class="badge text-bg-api-change">API Change</span> Backtesting and hyperparameter search no longer require repeating the `differentiation` of the forecaster in <code>[TimeSeriesFold]</code> or <code>[OneStepAheadFold]</code>. The `differentiation` argument of both folds, and `window_size` of <code>[OneStepAheadFold]</code>, are deprecated: they have no effect, emit a `FutureWarning` and will be removed in 0.29.0. ([#1423](https://github.com/skforecast/skforecast/pull/1423))

+ <span class="badge text-bg-fix">Fix</span> The `predict_interval` method of <code>[ForecasterStats]</code> returns the interval requested in `interval`; it always returned the 95% interval. ([#1416](https://github.com/skforecast/skforecast/pull/1416))

+ <span class="badge text-bg-fix">Fix</span> Forecasters no longer return NaN predictions without any error: those with a linear model of scikit-learn raise a `ValueError` when a predictor has a missing value when predicting, and so do all forecasters with `differentiation` when the series ends with a missing value. Multi-series backtesting warns about the NaN predictions that it leaves out of the metrics. ([#1432](https://github.com/skforecast/skforecast/pull/1432))

+ <span class="badge text-bg-fix">Fix</span> `freeze_params=True`, the default of <code>[backtesting_stats]</code>, reuses the model selected by automatic <code>[Arima]</code> and <code>[Ets]</code> in the first fit, as documented: the automatic selection runs once instead of in every fold (3.6 times faster with Arima and 8.4 with Ets over 20 folds). ([#1425](https://github.com/skforecast/skforecast/pull/1425))

+ <span class="badge text-bg-fix">Fix</span> Hyperparameter searches rank the candidates as intended in two cases where they did not: with a metric in which greater is better, such as `r2_score`, they ranked the worst candidate first and `return_best=True` refitted the forecaster with it; and multi-series searches ranked by the simple average of the metric instead of the weighted average, the default, when the series were evaluated on different numbers of points. ([#1431](https://github.com/skforecast/skforecast/pull/1431), [#1438](https://github.com/skforecast/skforecast/pull/1438))

+ <span class="badge text-bg-fix">Fix</span> <code>[mean_absolute_scaled_error]</code> and <code>[root_mean_squared_scaled_error]</code> can now compare models in backtesting and hyperparameter search: their scale no longer depends on the lags of the forecaster or on `refit`. ([#1471](https://github.com/skforecast/skforecast/pull/1471))

+ <span class="badge text-bg-fix">Fix</span> <code>[T0Adapter]</code> works again with the current versions of `tfc-t0`: it failed with `tfc-t0` 0.4 or later, the version installed by default. The backend is now installed with `pip install "tfc-t0[torch]>=0.6"`. ([#1385](https://github.com/skforecast/skforecast/issues/1385), [#1478](https://github.com/skforecast/skforecast/pull/1478))

!!! warning "Before upgrading"

    Some results change with this version, without any change in your code:

    + <code>[ForecasterStats]</code>: `predict_interval(interval=...)` returns the requested interval instead of the 95% one.

    + <code>[backtesting_stats]</code>, <code>[grid_search_stats]</code> and <code>[random_search_stats]</code> with automatic <code>[Arima]</code> or <code>[Ets]</code>: predictions and metrics change from the second fold, because the model selected in the first fit is reused. `freeze_params=False` in <code>[backtesting_stats]</code> gives the previous results; the searches have no such argument.

    + <code>[Ets]</code> with `lambda_auto=True`: `best_params_` contains the Box-Cox lambda selected in the fit and `lambda_auto=False`, so the model rebuilt from it keeps that lambda.

    + Hyperparameter searches with a metric in which greater is better (`r2_score`, `explained_variance_score`...) or, with <code>[ForecasterRecursiveClassifier]</code>, a loss (`zero_one_loss`): the order of the results and the model selected with `return_best` change, now to the best candidate.

    + Multi-series hyperparameter searches, including <code>[bayesian_search_foundation]</code>, with series evaluated on different numbers of points (series of different lengths or with gaps): the values of the aggregated metric columns move to their right column, so the order of the results and the model selected with `return_best` may change.

    + Hyperparameter searches with <code>[OneStepAheadFold]</code>: the metrics change with a forecaster with `differentiation` (usually they are lower), and the `pooling` columns of multi-series searches use only the series in `levels`. The model selected with `return_best` may change.

    + <code>[mean_absolute_scaled_error]</code> and <code>[root_mean_squared_scaled_error]</code> in backtesting and hyperparameter search: their values change, and so may the model selected with `return_best`. Custom metrics with a `y_train` argument receive the series before the first fold.

    + <code>[backtesting_forecaster_multiseries]</code>: the interval columns (`lower_bound`, `upper_bound`, quantiles...) of the dates without an observed value are NaN, as `pred` already was.

    + <code>[ForecasterRecursiveMultiSeries]</code> with an `encoding` other than `'onehot'` and series not given in alphabetical order: the rows of the predictions with `levels=None` and the keys of `in_sample_residuals_` follow the order of the series instead of the alphabetical order. The values are the same; pass `levels` to fix an order.

    + <code>[T0Adapter]</code>: the predictions of series forecast together change when they have different lengths or different exogenous variables, since each series now gets the forecast it has when predicted alone. With `tfc-t0` 0.6.1 or later (Python 3.11 or later), the backend also ignores an exogenous variable that is constant over the context of a series.

    + <code>[TabICLAdapter]</code> and <code>[TabPFNAdapter]</code>: the predictions change when a historical exogenous variable has no future values (for example, predicting without `exog` after fitting with it): it is now ignored, as the warning said.

    + <code>[select_features]</code> and <code>[select_features_multiseries]</code>: the selected features change with a selector that has an internal cross-validation (`RFECV`, `SequentialFeatureSelector`...) or an estimator that samples the records (for example, a random forest). Users who stay on skforecast 0.26.0 get similar folds by passing `cv=KFold(n_splits=3, shuffle=True, random_state=123)` to the selector.

    And some code needs to be updated:

    + Forecasters with a linear model of scikit-learn (`LinearRegression`, `Ridge`, `Lasso`...) raise a `ValueError` in `predict` when a predictor has a missing value, for example a gap in `exog`: fill the gaps or use an estimator that accepts missing values. This includes <code>[ForecasterRecursiveMultiSeries]</code> with `encoding='ordinal'` predicting a series not seen in training; use `encoding='onehot'` or `None` to predict it.

    + With `differentiation`, any estimator raises a `ValueError` when one of the last `differentiation` values of the series (or of `last_window`) is missing: fill it.

    + Backtesting keeps predicting as NaN the dates of those errors: with one series it raises a clear error if they are scored, and with several series it leaves them out of the metrics with a `MissingValuesWarning`.

    + Passing both `alpha` and `interval` to <code>[ForecasterStats]</code> or <code>[backtesting_stats]</code> raises a `ValueError`.

    + The outputs of the four backtesting functions have new columns: `step` and `y_true` before `pred` in the predictions (`estimator_id` moves first in <code>[backtesting_stats]</code> with several estimators), and `n_evaluated` at the end of the metrics, after `coverage` and `interval_width` when there is one prediction interval. The results of the hyperparameter searches have `n_evaluated` after the metrics. Update the code that compares the whole DataFrame, renames all its columns or selects them by position; `metric.iloc[0, 0]` is still the first metric.

    + The pinball loss of <code>[create_mean_pinball_loss]</code> is renamed to `mean_pinball_loss_q_<alpha>`, and a metric cannot be named `n_evaluated` or share its name with another metric.

    + A warnings filter by the message `NaNs detected` no longer matches the `MissingValuesWarning` of the training matrix (filter by the category), and the `externally_fitted` argument of the `split` method of <code>[OneStepAheadFold]</code> is removed.

    + <code>[T0Adapter]</code> requires `tfc-t0` 0.6 or later with its PyTorch runtime. With an older version, such as the `tfc-t0<0.4` needed by skforecast 0.26.0, loading the model raises an `ImportError`: upgrade with `pip install -U "tfc-t0[torch]>=0.6"`.

    See **Added**, **Changed** and **Fixed**.


**Added**

+ New <code>[TimestralAdapter]</code> in the `foundation` module for **Mistral AI Timestral** (`'mistralai/Timestral-*'` ids, from 5M to 209M parameters). It accepts past-only, known-future and categorical exogenous variables and returns 21 fixed quantile levels. The backend is installed from git (`pip install "timestral @ git+https://github.com/mistralai/timestral.git"`), and loading the weights raises a <code>[LicenseWarning]</code>. [User guide](../user_guides/foundation-forecasting-models.ipynb#mistral-ai-timestral) ([#1454](https://github.com/skforecast/skforecast/pull/1454), [#1459](https://github.com/skforecast/skforecast/pull/1459))

+ New <code>[TiRex2Adapter]</code> in the `foundation` module for **NX-AI TiRex-2** (`'NX-AI/TiRex-2'` ids). It accepts past-only and known-future exogenous variables, returns the quantiles `0.1` to `0.9` and forecasts up to 320 steps. The backend is installed with `pip install tirex-2` and requires Python >= 3.11. Thanks to [hossiendehghan989](https://github.com/hossiendehghan989) for contributing this adapter. [User guide](../user_guides/foundation-forecasting-models.ipynb#nx-ai-tirex-2) ([#1190](https://github.com/skforecast/skforecast/issues/1190), [#1341](https://github.com/skforecast/skforecast/pull/1341), [#1463](https://github.com/skforecast/skforecast/pull/1463))

+ The predictions of <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code>, <code>[backtesting_stats]</code> and <code>[backtesting_foundation]</code> have two new columns after `fold`: `step`, the step of the forecast horizon (from `gap + 1`), and `y_true`, the true value, so error and coverage by horizon no longer need a merge with the series. The metrics end with `n_evaluated`, the points evaluated, per series and summed in the aggregated rows. [User guide](../user_guides/backtesting.ipynb#error-and-coverage-by-forecast-horizon) ([#1437](https://github.com/skforecast/skforecast/pull/1437))

+ The metrics of the four backtesting functions add `coverage` and `interval_width` (mean width of the interval, in the units of the series) when the predictions define one interval: a float `interval`, or two quantiles, optionally with the median (`[0.1, 0.9]` or `[0.1, 0.5, 0.9]`), in `interval` or `quantiles`. In multi-series backtesting they are reported per series and in the aggregated rows. ([#1409](https://github.com/skforecast/skforecast/issues/1409), [#1420](https://github.com/skforecast/skforecast/pull/1420))

+ <code>[plot_prediction_intervals]</code> takes the true values from the `y_true` column of the backtesting predictions when `y_true` is not given, and `target_variable` can be omitted when `y_true` has a single column. Predictions of several series raise a `ValueError`: filter one level first. ([#1473](https://github.com/skforecast/skforecast/pull/1473))

+ `metric='root_mean_squared_error'` (RMSE, from scikit-learn) is accepted by name in backtesting and hyperparameter search, as `'mean_squared_error'` already was. Before, it had to be passed as a function. ([#1424](https://github.com/skforecast/skforecast/pull/1424))

+ Added `torch 2.15` compatibility.


**Changed**

*Performance*

+ With `n_jobs='auto'`, <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> run the folds sequentially when there is no refit or the work is too small to pay for starting the workers: a backtesting of a few seconds was up to 20 times slower than with `n_jobs=1`. Hyperparameter searches without refit also run sequentially (1.5 to 3.8 times faster in searches of about one second), except with a `HistGradientBoostingRegressor` or a `CatBoostRegressor`. Results are unchanged. [User guide](../faq/parallelization-skforecast.ipynb) ([#1475](https://github.com/skforecast/skforecast/pull/1475), [#1477](https://github.com/skforecast/skforecast/pull/1477))

+ With `n_jobs='auto'`, the folds of <code>[ForecasterRecursiveClassifier]</code> with a linear classifier such as `LogisticRegression` run in parallel (4.7 times faster with `refit=True`), and those of <code>[ForecasterRecursiveMultiSeries]</code> with a linear model of scikit-learn run sequentially, as in <code>[ForecasterRecursive]</code>. ([#1462](https://github.com/skforecast/skforecast/pull/1462))

+ Refitting <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> in parallel (`n_jobs` other than 1) is faster: <code>[backtesting_forecaster]</code> with `refit=True` and `n_jobs='auto'` takes 5 to 7 times less. Results are unchanged. ([#1460](https://github.com/skforecast/skforecast/pull/1460))

+ <code>[ForecasterRecursive]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> fit faster with `LinearRegression`, `Ridge`, `Lars` and `LassoLars` when the predictors are only lags: 5 to 33% less time in backtesting with `refit=True` and in hyperparameter searches. Predictions are unchanged (in-sample residuals can differ in the last decimals). ([#1469](https://github.com/skforecast/skforecast/pull/1469))

+ Forecasters with a `HistGradientBoostingRegressor` predict faster, since predictions of up to 100 rows (one step of a recursive forecast, or one row per series) use one thread: hyperparameter searches without refit take 13 to 20% less time. Predictions are unchanged. ([#1475](https://github.com/skforecast/skforecast/pull/1475))

+ The hyperparameter searches of multi-series forecasters are faster with metrics that do not use `y_train` (most of them): 19% less time with <code>[OneStepAheadFold]</code> and 8% with <code>[TimeSeriesFold]</code>. ([#1431](https://github.com/skforecast/skforecast/pull/1431))

+ The first fit of <code>[Ets]</code> in a new environment, when numba compiles its functions, takes about 40% less time. Estimates and selected models are unchanged. ([#1400](https://github.com/skforecast/skforecast/pull/1400))

*Forecasters*

+ When the training matrix has rows with missing values, <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> raise one `MissingValuesWarning` instead of two, with the number of rows dropped or kept. A filter by the message `NaNs detected` no longer matches; filter by the category. The classifier and the direct forecasters no longer warn that `exog` has missing values when training. ([#1466](https://github.com/skforecast/skforecast/pull/1466))

*Backtesting and hyperparameter search*

+ Backtesting and hyperparameter search with a forecaster with `differentiation` no longer require repeating it in <code>[TimeSeriesFold]</code> or <code>[OneStepAheadFold]</code>; it raised a `ValueError`, and grid and random search returned an empty DataFrame. The `differentiation` argument of both folds, and `window_size` of <code>[OneStepAheadFold]</code>, have no effect and are deprecated (`FutureWarning`, removed in 0.29.0). The unused `externally_fitted` argument of the `split` method of <code>[OneStepAheadFold]</code> is removed. ([#1423](https://github.com/skforecast/skforecast/pull/1423))

+ In backtesting and hyperparameter search, <code>[mean_absolute_scaled_error]</code> and <code>[root_mean_squared_scaled_error]</code> scale each error with the error of the naive forecast on the observations before that prediction, so models with the same errors get the same value. Before, the scale depended on the lags, on `refit` and, with multiple series, on passing them as a DataFrame or a dict. Custom metrics with `y_train` receive the series before the first fold. With multiple series, both metrics are 3 times faster. ([#1471](https://github.com/skforecast/skforecast/pull/1471))

+ The results of the hyperparameter searches include `n_evaluated`, the points evaluated by each candidate. A `MissingValuesWarning` at the end of the search lists the candidates with less than 95% of the points of the most complete one, whose metrics are not comparable, and how to compare them. A metric named `n_evaluated` raises a `ValueError`. [User guide](../user_guides/hyperparameter-tuning-and-lags-selection.ipynb#series-of-different-length-compare-candidates-on-the-same-points) ([#1447](https://github.com/skforecast/skforecast/pull/1447), [#1452](https://github.com/skforecast/skforecast/pull/1452), [#1456](https://github.com/skforecast/skforecast/pull/1456))

+ The hyperparameter searches show each warning of the candidates once, with the number of candidates that raise it, and report the candidates skipped with an error in a single warning, grouped by error. <code>[bayesian_search_forecaster]</code>, <code>[bayesian_search_forecaster_multiseries]</code> and <code>[bayesian_search_foundation]</code> now skip the trials whose evaluation raises an error, as grid and random search do, instead of stopping at the first one. Results are unchanged. ([#1452](https://github.com/skforecast/skforecast/pull/1452), [#1456](https://github.com/skforecast/skforecast/pull/1456))

+ <code>[grid_search_stats]</code>, <code>[random_search_stats]</code> and <code>[grid_search_equivalent_date]</code> raise a `ValueError` with the accepted names, before evaluating any candidate, when a metric name is not valid. They skipped every candidate with a warning and returned an empty DataFrame. ([#1431](https://github.com/skforecast/skforecast/pull/1431))

+ The `ValueError` of an invalid `initial_train_size` in backtesting and hyperparameter search says which limit is not met and shows the value received, also when it is a date. A value equal to the `window_size` of the forecaster, which left no data to train with and failed later with a less clear error, now raises it (except with <code>[ForecasterStats]</code>). ([#1456](https://github.com/skforecast/skforecast/pull/1456))

+ In <code>[backtesting_stats]</code> with several estimators, `estimator_id` is the first column of the predictions, as in its metrics. In <code>[backtesting_forecaster_multiseries]</code>, all the prediction columns, not only `pred`, are NaN at the dates without an observed value. ([#1437](https://github.com/skforecast/skforecast/pull/1437))

+ The function returned by <code>[create_mean_pinball_loss]</code> is named after its quantile (`mean_pinball_loss_q_0.9` instead of `mean_pinball_loss_q`), so the pinball losses of several quantiles are different columns of the backtesting metrics and of the search results. ([#1438](https://github.com/skforecast/skforecast/pull/1438))

*Statistical models*

+ In the `predict_interval` method of <code>[ForecasterStats]</code> and in <code>[backtesting_stats]</code>, `alpha` is an alias of `interval` (`alpha=0.05` is equivalent to `interval=[0.025, 0.975]`), and passing both raises a `ValueError`. Previously, `alpha` took precedence over `interval`. `interval` now comes before `alpha` in the signature. ([#1416](https://github.com/skforecast/skforecast/pull/1416))

*Datasets*

+ The `version` argument of <code>[fetch_dataset]</code>, <code>[load_demo_dataset]</code> and <code>[show_datasets_info]</code> is deprecated and has no effect: datasets are always fetched from the main branch of skforecast-datasets, which has no published versions. Passing it emits a `FutureWarning`; it will be removed in version 0.29.0. ([#1440](https://github.com/skforecast/skforecast/pull/1440))

+ <code>[fetch_dataset]</code> raises a `MissingValuesWarning` when setting the frequency adds rows with NaN for missing dates (currently only `wikipedia_visits`, with 59 missing days), and keeps the order of the series within each date when sorting long-format datasets. ([#1441](https://github.com/skforecast/skforecast/pull/1441))

*Dependencies*

+ Deprecated support for Python 3.10, which reached its end of life in October 2026. skforecast 0.27.0 is the last version that supports it: 0.28.0 will require Python 3.11 or later.


**Fixed**

*Forecasters*

+ Forecasters returned NaN predictions silently in two cases: with a linear model of scikit-learn when a predictor had a missing value (a gap in `exog`, or a series not seen in training with `encoding='ordinal'`), and with `differentiation` and any estimator when one of the last `differentiation` values of the series was missing. They now raise a `ValueError` naming the predictor or the series and the date. Backtesting still returns NaN for those dates, to evaluate the rest. ([#1432](https://github.com/skforecast/skforecast/pull/1432))

+ When missing values left no training sample, <code>[ForecasterRecursive]</code>, <code>[ForecasterDirect]</code> and the other machine learning forecasters advised `dropna_from_series = False`, which then failed with estimators that do not accept NaNs. The error now gives the largest lag and window feature and the fixes that work for the estimator. ([#1411](https://github.com/skforecast/skforecast/issues/1411), [#1422](https://github.com/skforecast/skforecast/pull/1422))

+ The `set_in_sample_residuals` method of <code>[ForecasterRecursive]</code>, <code>[ForecasterDirect]</code>, <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> raised a `CatBoostError` about `cat_features` with a `CatBoostRegressor` and categorical exogenous variables, while `fit(store_in_sample_residuals=True)` worked with the same data. ([#1354](https://github.com/skforecast/skforecast/issues/1354))

+ Fixed an issue in the forecasters with an `LGBMRegressor` where the predictions ignored its `n_jobs` (or `num_threads`) and used all the threads of the machine, which made recursive forecasts slower: <code>[backtesting_forecaster]</code> with `n_jobs=1` was 17 to 28 times slower on Linux under WSL2. Predictions are unchanged. ([#1464](https://github.com/skforecast/skforecast/pull/1464), [#1472](https://github.com/skforecast/skforecast/pull/1472))

*Multiple series*

+ <code>[ForecasterRecursiveMultiSeries]</code> raised a `KeyError` in `fit` and in backtesting when the series names were integers (dict keys, wide DataFrame columns or numeric ids in long data). The names are now kept as given; with `encoding='onehot'` the one-hot columns are named after the series as strings. ([#1357](https://github.com/skforecast/skforecast/issues/1357), [#1412](https://github.com/skforecast/skforecast/pull/1412))

+ In <code>[ForecasterRecursiveMultiSeries]</code>, the order of the series in the output of the predict methods with `levels=None` and in the in-sample residuals depended on `encoding`: the order in which the series were given with `'onehot'`, alphabetical with the other encodings. It now always follows the order in which the series were given. ([#1356](https://github.com/skforecast/skforecast/issues/1356), [#1435](https://github.com/skforecast/skforecast/pull/1435))

*Backtesting and hyperparameter search*

+ Hyperparameter searches ranked the candidates by the task of the forecaster (minimize in regression, maximize in classification), not by the metric: with `r2_score`, or `zero_one_loss` in classification, `return_best=True` refitted the worst candidate. The direction is now inferred from the metric (scikit-learn `*_score` metrics are maximized), a custom callable can set `greater_is_better`, and `direction` in `kwargs_create_study` also orders the results. ([#1431](https://github.com/skforecast/skforecast/pull/1431))

+ <code>[grid_search_forecaster_multiseries]</code>, <code>[random_search_forecaster_multiseries]</code>, <code>[bayesian_search_forecaster_multiseries]</code> and <code>[bayesian_search_foundation]</code> filled the aggregated metric columns in the wrong order: with the default `aggregate_metric`, `<metric>__weighted_average` held the average and `<metric>__average` the weighted average, and the candidates were ranked by the average. It only changed the results when the series were evaluated on different numbers of points. ([#1438](https://github.com/skforecast/skforecast/pull/1438))

+ Fixed three issues in the hyperparameter searches with <code>[OneStepAheadFold]</code>: with a forecaster with `differentiation`, the predictions evaluated carried the errors of all the previous ones, so the metrics were too high and the selected candidate could change; multi-series searches computed the `pooling` metric with every series when `levels` was a subset of them; and a candidate whose lags left no data to train with stopped the search with a `ValueError` instead of being skipped. ([#1447](https://github.com/skforecast/skforecast/pull/1447), [#1456](https://github.com/skforecast/skforecast/pull/1456), [#1471](https://github.com/skforecast/skforecast/pull/1471))

+ <code>[backtesting_forecaster_multiseries]</code> and <code>[backtesting_foundation]</code> silently left out of the metrics, including the aggregated ones, the series that could not be predicted in a fold (shorter than the window size, missing values in the last window or no observed values in the context window) and the NaN predictions of dates with observed values. A `MissingValuesWarning` now names those series and folds and gives the number of NaN predictions per series. ([#1406](https://github.com/skforecast/skforecast/issues/1406), [#1415](https://github.com/skforecast/skforecast/pull/1415), [#1432](https://github.com/skforecast/skforecast/pull/1432))

+ With a single series, <code>[backtesting_forecaster]</code>, <code>[backtesting_stats]</code> and <code>[backtesting_foundation]</code> raised `ValueError: Input contains NaN.` in the metric when `y` had missing values in the test set, so every candidate of a hyperparameter search with <code>[TimeSeriesFold]</code> failed. Those dates are now left out of the metrics, as in <code>[backtesting_forecaster_multiseries]</code>. When the predictions are NaN, the error gives their number, the first date, the likely cause and the remedy. ([#1432](https://github.com/skforecast/skforecast/pull/1432), [#1458](https://github.com/skforecast/skforecast/pull/1458))

+ <code>[backtesting_forecaster_multiseries]</code> and the hyperparameter searches of <code>[ForecasterRecursiveMultiSeries]</code> raised `ValueError: Length of '<series>' must be greater than the maximum window size needed by the forecaster` with series that start late or end early: with exactly `window_size` values in the training set of a fold, with a series that ended at the end of the training set (<code>[OneStepAheadFold]</code>) and in the refit of `return_best=True`. Those series are now left out; in the refit, with a `RuntimeWarning`. ([#1410](https://github.com/skforecast/skforecast/issues/1410), [#1418](https://github.com/skforecast/skforecast/pull/1418), [#1430](https://github.com/skforecast/skforecast/pull/1430), [#1456](https://github.com/skforecast/skforecast/pull/1456))

+ Fixed three more issues of <code>[backtesting_forecaster_multiseries]</code> and the multi-series hyperparameter searches with series of different lengths: an unrelated `ValueError` (`Found frequencies: []`) when no series could be trained or predicted in a fold, which is now skipped and listed in the `MissingValuesWarning`; a NaN `weighted_average` when a level had no observed values in its test set; and a valid `initial_train_size` rejected when every series was shorter than the span of all series. ([#1427](https://github.com/skforecast/skforecast/pull/1427), [#1430](https://github.com/skforecast/skforecast/pull/1430))

+ <code>[grid_search_forecaster]</code>, <code>[random_search_forecaster]</code> and their multiseries versions failed with a forecaster created with `lags=None` and only `window_features` (`TypeError: 'NoneType' object is not iterable`), and with a `None` element in `lags_grid` (`AttributeError`). A `None` element now evaluates a candidate without lags; if the forecaster has no `window_features`, a `ValueError` is raised before any candidate is evaluated. ([#1355](https://github.com/skforecast/skforecast/issues/1355), [#1388](https://github.com/skforecast/skforecast/pull/1388), [#1433](https://github.com/skforecast/skforecast/pull/1433), [#1434](https://github.com/skforecast/skforecast/pull/1434))

+ Backtesting with two metrics of the same name (a name and the function it names, two lambdas, the pinball losses of two quantiles) returned duplicated columns, and <code>[backtesting_forecaster_multiseries]</code> raised a `TypeError`. A `ValueError` now names the duplicated metrics, as the hyperparameter searches already did. ([#1438](https://github.com/skforecast/skforecast/pull/1438))

+ The warnings raised in the folds of <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code> and <code>[backtesting_stats]</code> that run in parallel processes ignored the warning filters, were repeated in every candidate of the hyperparameter searches and looked broken in Jupyter. They now reach the main process as with `n_jobs=1`, once the folds finish: with `warnings.simplefilter("error")`, the backtesting fails at the end, not in the first fold. ([#1467](https://github.com/skforecast/skforecast/pull/1467))

*Feature selection*

+ Since 0.26.0, <code>[select_features]</code> and <code>[select_features_multiseries]</code> passed the sampled records to the selector in time order, so an integer `cv` (for example, `RFECV(cv=3)`) validated on periods or, with <code>[ForecasterRecursiveMultiSeries]</code>, on whole series not seen in training: the selection was unstable and could keep almost no feature. The records are now passed in random order, still without replacement, and a `TimeSeriesSplit` as `cv` raises a warning. ([#1483](https://github.com/skforecast/skforecast/pull/1483))

+ <code>[RollingFeatures]</code> and <code>[RollingFeaturesClassification]</code> with an empty list of `stats` (for example, rebuilt from a feature selection that kept no window feature) raised `ValueError: max() iterable argument is empty`. They now raise a `ValueError` that suggests `window_features=None`. ([#1483](https://github.com/skforecast/skforecast/pull/1483))

*Statistical models*

+ Fixed an issue in the `predict_interval` method of <code>[ForecasterStats]</code> where `interval` was ignored unless `alpha=None` was also passed: `interval=[0.1, 0.9]` returned the 95% interval. <code>[backtesting_stats]</code> was not affected. ([#1416](https://github.com/skforecast/skforecast/pull/1416))

+ `freeze_params=True` (the default) in <code>[backtesting_stats]</code>, also used by <code>[grid_search_stats]</code> and <code>[random_search_stats]</code>, did not freeze anything: the automatic selection of <code>[Arima]</code> and <code>[Ets]</code> was repeated in every refit. The model selected in the first fit is now reused, 3.6 times faster with automatic Arima and 8.4 times with Ets (20 folds). With `lambda_auto=True`, `best_params_` of <code>[Ets]</code> stores the selected Box-Cox lambda. ([#1425](https://github.com/skforecast/skforecast/pull/1425))

+ Fixed two issues in <code>[backtesting_stats]</code>: `ValueError: Length of values (2) does not match length of index (1)` with a <code>[ForecasterStats]</code> with several estimators and overlapping folds (`fold_stride < steps`); and `BrokenProcessPool` with a <code>[Sarimax]</code>, `refit=True` and `n_jobs > 1` when the fitted model was large (for example, 2,000 observations with a weekly seasonal order), also in <code>[grid_search_stats]</code> and <code>[random_search_stats]</code>. ([#1419](https://github.com/skforecast/skforecast/pull/1419), [#1468](https://github.com/skforecast/skforecast/pull/1468))

*Foundation models*

+ Fixed three issues in <code>[T0Adapter]</code>: it failed with `tfc-t0` 0.4 or later (`TypeError: T0Forecaster.predict() got an unexpected keyword argument 'context'`); the forecast of a series changed when it was predicted together with longer series or with series that have other exogenous variables; and `torch_dtype` raised a `RuntimeError` in `predict`. It now requires `tfc-t0` 0.6 or later with its PyTorch runtime (`pip install "tfc-t0[torch]>=0.6"`), and `torch_dtype` enables mixed precision with `torch.bfloat16` or `torch.float16`. ([#1385](https://github.com/skforecast/skforecast/issues/1385), [#1478](https://github.com/skforecast/skforecast/pull/1478))

+ <code>[TabICLAdapter]</code> and <code>[TabPFNAdapter]</code> used the historical exogenous variables without future values (for example, when predicting without `exog` after fitting with it), although the `IgnoredArgumentWarning` said they were ignored: the predictions were wrong without any error (in a test with TabICL, around 5 for a series around -16). They are now removed before calling the model, so the predictions are those obtained without them. ([#1479](https://github.com/skforecast/skforecast/pull/1479))

+ Fixed two issues in <code>[FoundationModel]</code> and <code>[ForecasterFoundation]</code>: Moirai-2 with an MPS device with an index (`device='mps:0'`) moved the model to MPS, which uni2ts does not support, instead of falling back to CPU as with `device='mps'`; and a `MissingValuesWarning` said that the future `exog` had been reindexed when it covered every date of the forecast horizon but held missing values. ([#1450](https://github.com/skforecast/skforecast/pull/1450), [#1451](https://github.com/skforecast/skforecast/pull/1451))

*Drift detection*

+ Fixed two issues in <code>[PopulationDriftDetector]</code> with `category` data that has unused categories: a `ValueError` from `chi2_contingency` in `fit` and `predict` when a feature had categories with no observations, and a `KeyError` in `predict` with multiple series when the series level of the index had them. In addition, the `chi2_statistic` returned by `predict` could change in its last digits between Python sessions. ([#1445](https://github.com/skforecast/skforecast/pull/1445), [#1448](https://github.com/skforecast/skforecast/pull/1448))

*Datasets*

+ Fixed several issues in <code>[fetch_dataset]</code> and <code>[show_datasets_info]</code>: the `website_visits` and `m5` datasets were returned without a `DatetimeIndex`, with the warning `Could not preprocess dataset`; `kwargs_read` could not include `sep`; a missing parquet engine raised a `ValueError` instead of an `ImportError` suggesting `pip install pyarrow`; and `show_datasets_info` with a string printed one error per character. Large parquet datasets such as `m5` also need less memory to load (about 10 GB instead of more than 15 GB). ([#1402](https://github.com/skforecast/skforecast/pull/1402), [#1439](https://github.com/skforecast/skforecast/pull/1439))

*Plotting*

+ <code>[plot_residuals]</code> ignored the `fig` argument when another figure was active: the subplots were drawn on the active figure and `fig` was returned empty. ([#1386](https://github.com/skforecast/skforecast/issues/1386), [#1387](https://github.com/skforecast/skforecast/pull/1387))


## 0.26.0 <small>Oct 8, 2026</small> { id="0.26.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> New functions <code>[get_model_info]</code> and <code>[list_adapters]</code> in `skforecast.foundation` to query the capabilities and requirements of the foundation models (exogenous variable support, quantiles, backend package, license) without installing the backend or loading the weights. ([#1324](https://github.com/skforecast/skforecast/pull/1324))

+ <span class="badge text-bg-feature">Feature</span> The skforecast workflow skills can be installed in your own coding agent, as a Claude Code plugin or with `npx skills add skforecast/skforecast/skills`, and the documentation is available in [Context7](https://context7.com/skforecast/skforecast). [User guide](../quick-start/ai-assisted-forecasting.md#install-skforecast-context-in-your-agent) ([#1351](https://github.com/skforecast/skforecast/pull/1351))

+ <span class="badge text-bg-enhancement">Enhancement</span> Faster <code>[ForecasterRecursiveMultiSeries]</code> with many series: with 500 series, `fit` is 10 to 22% faster with LightGBM (more than 10 times with `series_weights`) and `predict` is 2.3 times faster (4.9 times with 5000 series). The predictions are the same. ([#1342](https://github.com/skforecast/skforecast/pull/1342), [#1363](https://github.com/skforecast/skforecast/pull/1363))

+ <span class="badge text-bg-enhancement">Enhancement</span> Faster <code>[Arima]</code>: seasonal models fit 1.4 to 2.2 times faster with the same results, and the automatic order selection is about 5 times faster in series with more than 150 observations. ([#1335](https://github.com/skforecast/skforecast/pull/1335), [#1374](https://github.com/skforecast/skforecast/pull/1374))

+ <span class="badge text-bg-api-change">API Change</span> The minimum supported versions of pandas and scikit-learn are now 2.2 and 1.6 (previously 2.1 and 1.4). ([#1348](https://github.com/skforecast/skforecast/pull/1348))

+ <span class="badge text-bg-fix">Fix</span> <code>[Ets]</code> now estimates its smoothing parameters. In models without a damped trend they stayed at their starting values (alpha=0.1, beta=0.01, gamma=0.01). The estimates now agree with `statsmodels` and R's `forecast::ets`. ([#1337](https://github.com/skforecast/skforecast/pull/1337))

+ <span class="badge text-bg-fix">Fix</span> <code>[Arima]</code> models with exogenous variables returned wrong coefficients and predictions when they had two or more regressors (for example, one exogenous variable plus the intercept). They now match `statsmodels` SARIMAX.

+ <span class="badge text-bg-fix">Fix</span> <code>[ForecasterRecursiveMultiSeries]</code> with `encoding='onehot'` returned wrong predictions when the series were not in alphabetical order, for example when they were named `'s1'` to `'s10'`. ([#1342](https://github.com/skforecast/skforecast/pull/1342))

+ <span class="badge text-bg-docs">Docs</span> New [home page](../README.md) of the documentation, and the [examples and tutorials](../examples/examples_english.md) pages are now a card grid grouped by topic that lists every example in the three languages. ([#1323](https://github.com/skforecast/skforecast/pull/1323))

!!! warning "Before upgrading"

    Some results change with this version, without any change in your code:

    + <code>[Ets]</code>: estimates, predictions, prediction intervals and the model chosen by the automatic selection change, because the smoothing parameters are now estimated.
    + <code>[Arima]</code>: predictions change in models with exogenous variables, a Box-Cox transformation or missing values; prediction intervals are slightly wider; and the automatic order selection can choose another model (use `approximation=False` to fit every candidate by maximum likelihood, as before).
    + <code>[ForecasterRecursiveMultiSeries]</code>: predictions change with `encoding='onehot'` when the series are not in alphabetical order, and a wide `exog` is now aligned with the predictions by index instead of by position.
    + <code>[select_features]</code>, <code>[select_features_multiseries]</code> and, with optuna 5.0, the Bayesian search functions can return different results for the same `random_state`.

    And some code needs to be updated: the minimum versions of pandas, scikit-learn, numpy, statsmodels and keras are higher, `cast_exog_dtypes` is removed and <code>[save_forecaster]</code> names its files differently. See **Changed**.


**Added**

+ New functions <code>[get_model_info]</code> and <code>[list_adapters]</code> in `skforecast.foundation`. They return a <code>[FoundationModelInfo]</code> with the capabilities and requirements of a foundation model: adapter, default `context_length`, covariate support, supported quantiles, backend package, authentication, repository of the weights and license. `list_adapters(as_frame=True)` returns them as a pandas DataFrame. ([#1324](https://github.com/skforecast/skforecast/pull/1324), [#1332](https://github.com/skforecast/skforecast/pull/1332))

+ New argument `include_drift` in <code>[Arima]</code> to include a linear drift term when the order is specified manually (`d + D <= 1`), equivalent to `include.drift` in R's `forecast::Arima`. `best_params_` now includes `fit_intercept` and `include_drift`, so `set_params` fits exactly the selected model.

+ The skforecast workflow skills can be installed in your own coding agent: as a Claude Code plugin (`/plugin marketplace add skforecast/skforecast`) or, for Cursor, GitHub Copilot, Codex, Gemini CLI and other agents, with `npx skills add skforecast/skforecast/skills`. The documentation is also available in [Context7](https://context7.com/skforecast/skforecast) as `/skforecast/skforecast`. [User guide](../quick-start/ai-assisted-forecasting.md#install-skforecast-context-in-your-agent) ([#1351](https://github.com/skforecast/skforecast/pull/1351))

+ Added `statsmodels 0.15` compatibility. ([#1377](https://github.com/skforecast/skforecast/pull/1377))

+ Added `optuna 5.0` compatibility. Its `TPESampler` suggests different values, so the results of the Bayesian search functions for a given `random_state` may differ from those obtained with optuna 4.x.


**Changed**

*Performance*

+ `numba` is loaded on the first use of <code>[RollingFeatures]</code> or <code>[RollingFeaturesClassification]</code> instead of when skforecast is imported, which removes around 0.3 seconds from the import of every forecaster module. ([#1317](https://github.com/skforecast/skforecast/pull/1317))

+ `fit` of <code>[ForecasterRecursiveMultiSeries]</code> is faster and uses less memory with many series. With 500 series and LightGBM, it is 10 to 22% faster, about 3 times faster with `encoding='onehot'` and more than 10 times faster with `series_weights`. Results are unchanged. ([#1342](https://github.com/skforecast/skforecast/pull/1342))

+ The prediction methods of <code>[ForecasterRecursiveMultiSeries]</code> are faster with many series: with 24 lags and 24 steps, `predict` is 2.3 times faster with 500 series and 4.9 times faster with 5000. ([#1363](https://github.com/skforecast/skforecast/pull/1363))

+ Forecasters with an `ExtraTreesRegressor` or an `ExtraTreeRegressor` predict about 15 times faster (33 ms instead of 508 ms for 100 steps with 100 trees), with the same predictions. ([#1363](https://github.com/skforecast/skforecast/pull/1363))

+ <code>[Arima]</code> is faster with identical results: seasonal models fit 1.4 to 2.2 times faster, and models with an intercept or exogenous variables up to 1.5 times faster on long series. ([#1335](https://github.com/skforecast/skforecast/pull/1335))

+ The automatic order selection of <code>[Arima]</code> (`order=None`) now applies `approximation` as documented: when it is active (by default, more than 150 observations or `m > 12`), the candidates are fitted with conditional sum of squares and only the selected model by maximum likelihood, as R's `forecast::auto.arima`. The search is about 5 times faster and can select a different model; use `approximation=False` for the previous behavior. ([#1374](https://github.com/skforecast/skforecast/pull/1374))

+ <code>[multivariate_time_series_corr]</code> is 3 to 9 times faster with `method='spearman'` or `'kendall'`, and backtesting and hyperparameter search copy a <code>[ForecasterRnn]</code> twice as fast. ([#1363](https://github.com/skforecast/skforecast/pull/1363))

*Forecasters*

+ <code>[ForecasterRecursiveMultiSeries]</code> raises a `ValueError` when the estimator modifies the training matrix in place, for example `LinearRegression(copy_X=False)` or a pipeline with `StandardScaler(copy=False)`. These estimators could give wrong residuals or search metrics without any warning. Use the default copy behavior of the estimator. ([#1342](https://github.com/skforecast/skforecast/pull/1342))

+ In the matrices returned by `create_train_X_y` of <code>[ForecasterRecursiveMultiSeries]</code>, the one-hot columns of the series and the integer calendar features are now `float`, as in `create_predict_X` and in the other forecasters. ([#1342](https://github.com/skforecast/skforecast/pull/1342))

+ `set_out_sample_residuals` issues a <code>[ResidualsUsageWarning]</code> when there are, on average, fewer than 10 residuals per bin, because the intervals obtained with `use_binned_residuals=True` are then too narrow. Provide more residuals, reduce `n_bins` or predict with `use_binned_residuals=False`. [User guide](../user_guides/probabilistic-forecasting-bootstrapped-residuals.ipynb#intervals-conditioned-on-predicted-values-binned-residuals) ([#1364](https://github.com/skforecast/skforecast/pull/1364))

+ The `__repr__` and `summary` of <code>[ForecasterStats]</code> only show the estimator parameters that differ from their default values. All of them are still available in `estimator_params_`.

+ Corrected type hints that made static type checkers (Pyright, Pylance) report errors on valid calls, for example `interval` and `quantiles` given as tuples or `lags` as a numpy array. Behavior at runtime is the same. ([#1379](https://github.com/skforecast/skforecast/pull/1379))

*Statistical models*

+ <code>[Arima]</code> corrects the innovation variance `sigma2_` for the degrees of freedom, as R's `forecast::Arima`. Prediction intervals are slightly wider (1 to 4% in series of 70 to 150 observations) and closer to their nominal coverage; point predictions, coefficients and information criteria are unchanged. The maximum likelihood estimate is available in `model_['sigma2_ml']`. ([#1365](https://github.com/skforecast/skforecast/issues/1365), [#1369](https://github.com/skforecast/skforecast/pull/1369))

+ In <code>[Arima]</code>, the in-sample fitted values and residuals of the first `d + D * m` observations are now NaN, because they have no meaningful one-step-ahead prediction. `get_score` and `summary` ignore them.

+ The prediction intervals of <code>[Ets]</code> models with damped additive trend and additive seasonality use the analytical forecast variance, as R's `forecast.ets`, instead of simulated paths, so they no longer carry sampling noise. ([#1371](https://github.com/skforecast/skforecast/pull/1371))

*Feature selection*

+ <code>[select_features]</code> and <code>[select_features_multiseries]</code> sample the records without replacement and keep them in their original order, so selectors with internal cross-validation no longer see the same record in train and validation. The selected features for a given `random_state` may differ from previous versions. ([#1327](https://github.com/skforecast/skforecast/pull/1327))

*Foundation models*

+ The <code>[LicenseWarning]</code> of TabPFN-TS names the license of the weights that are actually downloaded, `TabPFN-3.5 License v1.0`, and `tabpfn-time-series>=1.3` is the documented minimum version of the backend. ([#1332](https://github.com/skforecast/skforecast/pull/1332))

+ The `theforecastingcompany/t0*` checkpoints are no longer gated on the Hugging Face Hub, so they can be used without accepting the license or authenticating. ([#1332](https://github.com/skforecast/skforecast/pull/1332))

*Save and load*

+ <code>[save_forecaster]</code> keeps the dots in `file_name` and adds the extension of the backend: `'model_v1.2'` is saved as `'model_v1.2.joblib'` instead of `'model_v1.joblib'`, which silently overwrote `'model_v1.1'`. Extensions other than those of the backends are also kept (`'model.bin'` is saved as `'model.bin.joblib'`). [User guide](../user_guides/save-load-forecaster.ipynb#pickle-backend) ([#1350](https://github.com/skforecast/skforecast/pull/1350))

+ <code>[save_forecaster]</code> saves the `.py` files of the custom weight functions in the folder of the forecaster file instead of the working directory, so forecasters saved in different folders no longer overwrite each other's functions. [User guide](../user_guides/save-load-forecaster.ipynb#forecaster-with-custom-features) ([#1353](https://github.com/skforecast/skforecast/pull/1353))

+ <code>[show_versions]</code> also reports the versions of scipy, statsmodels, matplotlib, torch, lightgbm, xgboost, catboost, skops and cloudpickle. ([#1348](https://github.com/skforecast/skforecast/pull/1348))

*Dependencies*

+ The minimum supported versions of pandas and scikit-learn are now 2.2 and 1.6 (previously 2.1 and 1.4). With the older versions, `fit` failed with nullable dtypes and `ExtraTreesRegressor` did not handle missing values. ([#1348](https://github.com/skforecast/skforecast/pull/1348))

+ The minimum supported versions of numpy, statsmodels and keras are now 1.26.1, 0.13.2 and 3.3 (previously 1.26, 0.13 and 3.0). The previous minimums could not be installed or failed with the other supported dependencies. ([#1360](https://github.com/skforecast/skforecast/pull/1360))

+ Removed the function `cast_exog_dtypes` from `skforecast.utils`. It was not used by skforecast and did not work as documented. Use `exog.astype(exog_dtypes)` instead. ([#1348](https://github.com/skforecast/skforecast/pull/1348))

*Documentation*

+ New [home page](../README.md) and GitHub README, and the [examples and tutorials](../examples/examples_english.md) pages (English, Spanish and Chinese) are a card grid grouped by topic that lists every example in the three languages. The site serves its fonts and scripts from its own domain, so visitors no longer connect to third parties. ([#1323](https://github.com/skforecast/skforecast/pull/1323))

+ The [probabilistic forecasting overview](../user_guides/probabilistic-forecasting-overview.md) explains which residuals to use (in-sample or out-of-sample, binned), compares the methods in a table and adds a section on how to evaluate prediction intervals. Three new animations show how each method builds the interval, how the type of residuals changes its coverage, and how coverage and width measure the quality of an interval. ([#1393](https://github.com/skforecast/skforecast/pull/1393))

+ The backtesting user guide shows how to align the folds with calendar months (retrain at the end of each month and forecast the whole next month), combining `fold_stride` and `skip_folds`. [User guide](../user_guides/backtesting.ipynb#backtesting-with-calendar-month-folds) ([#1401](https://github.com/skforecast/skforecast/pull/1401))

+ The [user guides index](../user_guides/table-of-contents.md) is a card grid with one card per section, and the navigation of the user guides is reorganised: new Data section, and the migration guide, drift detection, GPU and training matrices guides move to the section they belong to. ([#1393](https://github.com/skforecast/skforecast/pull/1393))

+ The [FAQ and forecasting tips index](../faq/table-of-contents.md) is a card grid like the user guides index, and the FAQ navigation is grouped in four sections: forecasting tips, model evaluation, feature engineering and performance optimization. The FAQ pages are no longer repeated inside the user guides navigation. ([#1403](https://github.com/skforecast/skforecast/pull/1403))

+ New user guide [Migrating from Prophet to skforecast](../user_guides/migrate-from-prophet.ipynb): how seasonalities, holidays, regressors, prediction intervals and cross-validation translate to skforecast, with side-by-side backtests of both libraries on the same folds. ([#1398](https://github.com/skforecast/skforecast/pull/1398))

+ New user guide [Comparing forecasting models](../user_guides/comparing-forecasting-models.ipynb): machine learning (Ridge, LightGBM), foundation (Chronos-2), statistical (AutoARIMA, AutoETS) and deep learning (LSTM) models evaluated with the same backtesting on three datasets, with their accuracy, interval coverage and computation time.


**Fixed**

*Forecasters*

+ Fixed an issue in the forecasters with an `XGBRegressor` where the predictions differed from those of `XGBRegressor.predict`: all the trees were used even when early stopping had selected a better iteration, and a `missing` value set by the user was ignored. `booster='gblinear'` raised an `XGBoostError`. ([#1344](https://github.com/skforecast/skforecast/pull/1344))

+ Fixed an issue where a user subclass of a scikit-learn linear model, `RandomForestRegressor` or `DecisionTreeRegressor` that overrides `predict` (for example, a `Ridge` that clips its predictions at 0) was predicted as its base class. ([#1344](https://github.com/skforecast/skforecast/pull/1344))

+ Fixed an issue in <code>[ForecasterRecursive]</code> and <code>[ForecasterRecursiveMultiSeries]</code> with an `XGBRegressor` or an `LGBMRegressor` on GPU: `device='cuda:0'` raised a `ValueError` in the prediction methods, and the device of the estimator was not restored as it was after predicting (in LightGBM, `'cuda'` became `'gpu'`). ([#1349](https://github.com/skforecast/skforecast/pull/1349))

+ Fixed an issue in <code>[ForecasterRecursiveClassifier]</code> with a `CatBoostClassifier`, where `predict`, `predict_proba` and <code>[backtesting_forecaster]</code> raised a `CatBoostError` about `cat_features`. ([#1349](https://github.com/skforecast/skforecast/pull/1349))

+ Fixed an issue in <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> with `differentiation` where the predictions were wrong when `steps` was not consecutive from 1 (for example, `steps=[3, 4, 5]`). It also affected backtesting and hyperparameter search with `gap > 0`. ([#1345](https://github.com/skforecast/skforecast/pull/1345))

+ `predict` accepted an `exog` whose index did not follow the frequency of the series (gaps, duplicated dates or another frequency) and used its values by position, so the predictions used the values of other dates. It now raises a `ValueError` that shows the first date that does not match. ([#1346](https://github.com/skforecast/skforecast/pull/1346))

+ A `last_window` DataFrame with several columns was accepted by the single series forecasters, which mixed the values of its columns in the lags. It now raises a `ValueError`. ([#1346](https://github.com/skforecast/skforecast/pull/1346))

+ An `exog` Series named as one of the exogenous variables used in training, when the forecaster was trained with more of them, raised a `KeyError` or was filled with NaN. The prediction methods now report the missing columns. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

+ `lags`, `steps`, `levels` and `window_sizes` given as numpy integers, numpy arrays or a pandas Index (for example, `lags=np.int64(3)` or `levels=series.columns`) raised different errors. They are now accepted, booleans are rejected, and `steps=0` or an empty list raise a descriptive `ValueError`. ([#1361](https://github.com/skforecast/skforecast/pull/1361), [#1362](https://github.com/skforecast/skforecast/pull/1362), [#1363](https://github.com/skforecast/skforecast/pull/1363))

+ Exogenous variables whose categories are nullable integers (`Int32`) raised a `TypeError`, and `UInt8` or pyarrow numeric columns issued a false `DataTypeWarning`. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

+ Fixed an issue where `fit` raised `AttributeError: Estimator functiontransformer does not provide get_feature_names_out` when `transformer_exog` or `transformer_y` was a scikit-learn `Pipeline` or `ColumnTransformer` with a step that does not implement `get_feature_names_out`. ([#1361](https://github.com/skforecast/skforecast/pull/1361))

+ The forecasters removed `sample_weight` (and <code>[ForecasterRnn]</code>, `series_val` and `exog_val`) from the `fit_kwargs` dict passed by the user, so it could not be reused. The dict is now copied. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

+ `weight_func` can be a `functools.partial` or a callable object. Before, the forecasters raised a `TypeError` because they read its source code. ([#1353](https://github.com/skforecast/skforecast/pull/1353))

+ The prediction methods no longer issue a `MissingValuesWarning` for missing values of `last_window` that are not used to predict, and <code>[ForecasterRecursiveMultiSeries]</code> no longer issues the one about `exog` twice. ([#1362](https://github.com/skforecast/skforecast/pull/1362), [#1375](https://github.com/skforecast/skforecast/pull/1375))

+ <code>[RollingFeatures]</code> raised `TypeError: argument of type 'NoneType' is not iterable` when `kwargs_stats=None`. `None` is now the default and is replaced by `{'ewm': {'alpha': 0.3}}`. ([#1320](https://github.com/skforecast/skforecast/pull/1320))

+ Fixed an issue in <code>[ForecasterRnn]</code> where `predict` with a `last_window` without one of the series used as input used another column in its place, so the predictions were wrong. It now raises a `ValueError`. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

+ When matplotlib, statsmodels or keras were installed but failed to import, a misleading `ModuleNotFoundError` hid the real error, and in Python 3.14 any failure of the `keras` import was reported as TensorFlow not supporting Python 3.14. The original error is now raised. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

*Time zones and dates*

+ Fixed two issues with time zone aware indexes in a time zone with daylight saving time (for example, `Europe/Madrid`) and a frequency of days or longer. When the dates generated by skforecast crossed a daylight saving change, `predict`, backtesting and the reshape functions raised `AmbiguousTimeError` or returned timestamps shifted one hour. Intraday frequencies and indexes without time zone were not affected. ([#1343](https://github.com/skforecast/skforecast/pull/1343))

+ A date without time zone, given as `steps` in `predict` or as `initial_train_size` in <code>[TimeSeriesFold]</code> and <code>[OneStepAheadFold]</code>, raised `TypeError: Cannot compare tz-naive and tz-aware timestamps` with a time zone aware index. It is now interpreted in the time zone of the index. ([#1361](https://github.com/skforecast/skforecast/pull/1361))

+ Fixed an issue in <code>[TimeSeriesFold]</code> and <code>[OneStepAheadFold]</code> where `initial_train_size` given as a date was converted into a wrong number of training observations when the index had no frequency (for example, 2 instead of 25 with an hourly index). ([#1361](https://github.com/skforecast/skforecast/pull/1361))

*Multiple series*

+ Fixed an issue in <code>[ForecasterRecursiveMultiSeries]</code> with `encoding='onehot'` where the predictions were wrong when the series were not in alphabetical order, which includes names such as `'s1'` to `'s10'`. It affected the prediction methods and backtesting since at least version 0.19.0. ([#1342](https://github.com/skforecast/skforecast/pull/1342))

+ Fixed an issue in <code>[ForecasterRecursiveMultiSeries]</code> where a wide `exog` (the same values for all the series) was used by position in the prediction methods, so an `exog` that did not start at the first step predicted gave wrong predictions without any error. It is now aligned by date, as in `fit` and backtesting. An `exog` whose index does not match the index of the predictions is filled with NaN: give it the index of the predictions. ([#1346](https://github.com/skforecast/skforecast/pull/1346))

+ Fixed several issues with the `exog` of <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterFoundation]</code>: an `exog` with the same length as its series but different dates is now aligned by date, an `exog` with the dates in descending order is no longer ignored, and a Series without name or duplicated column names raise a descriptive `ValueError`. ([#1362](https://github.com/skforecast/skforecast/pull/1362), [#1375](https://github.com/skforecast/skforecast/pull/1375))

+ <code>[ForecasterRecursiveMultiSeries]</code> accepted a dict of series with different time zones and only predicted some of them. A `ValueError` that lists the time zones is now raised, also in <code>[ForecasterFoundation]</code>. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

+ <code>[ForecasterRecursiveMultiSeries]</code> raised `TypeError: boolean value of NA is ambiguous` in `fit` when a series with a nullable or pyarrow dtype started or ended with missing values. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

+ `set_in_sample_residuals` of <code>[ForecasterRecursiveMultiSeries]</code> raised `KeyError: '[...] not in index'` when the series had a `RangeIndex` and more than 10,000 training residuals. ([#1342](https://github.com/skforecast/skforecast/pull/1342))

+ The probabilistic prediction methods of <code>[ForecasterRecursiveMultiSeries]</code> raised `ValueError: Residuals for level 'b' are None` when a level that was not predicted had no residuals. ([#1362](https://github.com/skforecast/skforecast/pull/1362))

*Backtesting, hyperparameter search and feature selection*

+ Fixed two issues in <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> with `refit` and `use_in_sample_residuals=False`: the intervals could be built with the residuals of a different bin, and <code>[ForecasterDirectMultiVariate]</code> raised `TypeError: 'NoneType' object is not subscriptable`. ([#1321](https://github.com/skforecast/skforecast/pull/1321))

+ Fixed two issues in the multi-series hyperparameter search with <code>[OneStepAheadFold]</code> that gave wrong metrics without any warning: when the forecaster had already been fitted with other series, and with `encoding='ordinal_category'` and a `CatBoostRegressor` when a series had no data in the test period. ([#1342](https://github.com/skforecast/skforecast/pull/1342), [#1349](https://github.com/skforecast/skforecast/pull/1349))

+ If the internal copy of the forecaster failed in the backtesting, hyperparameter search or feature selection functions, the forecaster passed by the user lost its fitted estimator, residuals and last window. It is no longer modified. ([#1363](https://github.com/skforecast/skforecast/pull/1363))

+ <code>[select_features]</code> and <code>[select_features_multiseries]</code> fitted the selector with a single record when `subsample=1` was an integer, and their `verbose` header said "Recursive feature elimination" for any selector. `subsample` is now always a proportion. ([#1327](https://github.com/skforecast/skforecast/pull/1327))

+ Fixed three issues in <code>[backtesting_stats]</code>: `IndexingError: Too many indexers` with `gap > 0`, a single estimator and no interval (also in <code>[grid_search_stats]</code> and <code>[random_search_stats]</code>); an `estimator_params` column not aligned with `estimator_id` with several estimators; and a confusing `NotImplementedError` with an intermittent `refit`. ([#1331](https://github.com/skforecast/skforecast/pull/1331))

*Arima*

+ Fixed an issue where the coefficients of the exogenous variables, the intercept and the drift were wrong when the model had two or more of them (for example, one exogenous variable plus the intercept). `coef_` and the predictions could be far from the data. They now match `statsmodels` SARIMAX.

+ Fixed an issue in <code>[Arima]</code> and <code>[Ets]</code> where `get_params` did not return all the constructor parameters. <code>[ForecasterStats]</code>, <code>[backtesting_stats]</code> and the search functions clone the estimator, so the automatic selection settings of `Arima` (`max_p`, `stepwise`, `ic`, `lambda_bc`...) and `lambda_param`, `bounds` and `ic` of `Ets` were silently reset to their defaults.

+ Fixed several issues of the automatic model selection (`order=None`) when the selected model had a drift term: `predict` raised `ValueError: matmul: ...` with exogenous variables, <code>[backtesting_stats]</code> with `freeze_params=True` lost the drift, and perfectly linear series got flat forecasts.

+ Fixed the Box-Cox transformation (`lambda_bc`, `biasadj`). With a manual order it was silently ignored, and with automatic selection the fitted values and residuals were left on the transformed scale.

+ Fixed an issue in models estimated by maximum likelihood on series with missing values, where the uncertainty did not grow over the gaps. It affected coefficients, fitted values and prediction intervals. ([#1335](https://github.com/skforecast/skforecast/pull/1335))

+ Predictions, intervals and fitted values were NaN when the estimated AR coefficients were not stationary, which could happen with `enforce_stationarity=False` or `method='CSS'`. ([#1374](https://github.com/skforecast/skforecast/pull/1374))

+ The BIC and the AICc are now computed for models with a manual order. Before, `bic_` was `None` and `get_info_criteria('bic')` returned NaN.

+ The automatic selection of the differencing orders follows R's `forecast::ndiffs` and `forecast::nsdiffs` in two cases where it could differ: series with fewer than 19 observations and series with a seasonal strength close to the threshold. ([#1367](https://github.com/skforecast/skforecast/pull/1367), [#1368](https://github.com/skforecast/skforecast/pull/1368))

*Ets*

+ Fixed the estimation of the smoothing parameters. In models without a damped trend they stayed at their starting values (alpha=0.1, beta=0.01, gamma=0.01), and the automatic model selection compared these unfitted models. Fixed parameters (`alpha`, `beta`, `gamma`, `phi`) were estimated anyway. Estimates and predictions change, and the log-likelihoods now match those of `statsmodels` and R's `forecast::ets`. ([#1337](https://github.com/skforecast/skforecast/pull/1337))

+ Fixed the Box-Cox transformation: `lambda_auto=True` always selected `lambda=-1` (it now uses Guerrero's method, as R), and the bias adjustment and the prediction intervals were not back-transformed correctly. ([#1337](https://github.com/skforecast/skforecast/pull/1337))

+ The automatic model selection (`model='ZZZ'`) ignored `lambda_param` and `bias_adjust`, and its AICc did not count the variance as a parameter, which can change the selected model for short series. ([#1337](https://github.com/skforecast/skforecast/pull/1337), [#1366](https://github.com/skforecast/skforecast/pull/1366))

+ The prediction intervals of models with multiplicative errors were simulated without a seed, so `predict_interval` returned different values on every call. They were also `NaN` in damped trend models with `phi` fixed to 1. ([#1337](https://github.com/skforecast/skforecast/pull/1337))

+ <code>[Ets]</code> raises a `ValueError` when a model with multiplicative components is fitted to a series with zero or negative values, and when `model` is not valid (before, a `KeyError`). ([#1337](https://github.com/skforecast/skforecast/pull/1337))

*Other statistical models*

+ <code>[acf]</code>, <code>[pacf]</code> and <code>[calculate_lag_autocorrelation]</code> with missing values inside the series: the autocorrelation now uses the same estimator as R's `acf(na.action = na.pass)`, and the partial autocorrelation no longer returns values outside [-1, 1]. ([#1370](https://github.com/skforecast/skforecast/pull/1370))

+ Fixed an issue in <code>[Arar]</code> where `fit` overwrote `max_ar_depth` and `max_lag` when they were `None`, so refitting on another series reused the limits of the first one. The values used are stored in `max_ar_depth_` and `max_lag_`.

+ Fixed three errors in the prediction methods of <code>[ForecasterStats]</code> with `last_window`: with a single observation and a `transformer_y` with pandas output, and, with a <code>[Sarimax]</code> estimator, when the name of `last_window` or `last_window_exog` was not the one used in `fit`. ([#1361](https://github.com/skforecast/skforecast/pull/1361), [#1375](https://github.com/skforecast/skforecast/pull/1375))

*Foundation models*

+ <code>[FoundationModel]</code> now raises a `ValueError` when it is created with a Chronos (T5), Chronos-Bolt, Moirai 1.x or Moirai-MoE checkpoint. They were accepted but failed later, because only Chronos-2 and Moirai-2 are supported by their adapters. ([#1324](https://github.com/skforecast/skforecast/pull/1324))

+ The `supports_categorical_features` tag of <code>[ForecasterFoundation]</code> was always `True`. It is now only `True` for Chronos-2. ([#1324](https://github.com/skforecast/skforecast/pull/1324))

+ `fit` of <code>[FoundationModel]</code> stored `exog` when the model does not support exogenous variables (TimesFM 2.5 and Moirai-2). It is now ignored with an `IgnoredArgumentWarning`, as in <code>[ForecasterFoundation]</code>. ([#1329](https://github.com/skforecast/skforecast/pull/1329))

*Save and load*

+ Fixed several issues in <code>[save_forecaster]</code> and <code>[load_forecaster]</code> with `backend='skops'`: forecasters with a time zone aware index, a frequency below one second, a `pd.DateOffset` frequency or categorical exogenous variables could not be saved or loaded, and the time zone was loaded as a fixed UTC offset. Saving and loading long series is also much faster. Files saved with previous versions are still loaded. ([#1352](https://github.com/skforecast/skforecast/pull/1352))

+ Forecasters with <code>[RollingFeatures]</code> or <code>[RollingFeaturesClassification]</code> kept a reference to their training series, so it was written to the file (16 MB instead of 6 KB with 500,000 values) and `backend='skops'` failed. ([#1352](https://github.com/skforecast/skforecast/pull/1352))

+ Fixed two issues in the `.py` files that <code>[save_forecaster]</code> writes for the custom weight functions: they did not include the imports used by the function, so refitting the loaded forecaster raised `NameError: name 'np' is not defined`, and non-ASCII characters failed on Windows. ([#1350](https://github.com/skforecast/skforecast/pull/1350), [#1353](https://github.com/skforecast/skforecast/pull/1353))

+ <code>[save_forecaster]</code> no longer asks to save the class manually when the `window_features` include a <code>[RollingFeaturesClassification]</code>. ([#1350](https://github.com/skforecast/skforecast/pull/1350))

*Plotting*

+ <code>[plot_prediction_distribution]</code> raised a `KeyError` when `bootstrapping_predictions` had an integer index, as returned by a forecaster trained without a datetime index. ([#1359](https://github.com/skforecast/skforecast/pull/1359))


## 0.25.0 <small>Sep 11, 2026</small> { id="0.25.0" }

The main changes in this release are:

+ <span class="badge text-bg-docs">Docs</span> New user guide about foundation forecasting with heterogeneous series: different lengths, exogenous variables and missing values. [User guide](../user_guides/foundation-forecasting-with-heterogeneous-series.ipynb)

+ <span class="badge text-bg-feature">Feature</span> <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> now accept heterogeneous multi-series input: series of different lengths, a different subset of exogenous columns per series, and NaN values in the target.

+ <span class="badge text-bg-feature">Feature</span> New <code>[TimesFM3Adapter]</code> adds support for **Google TimesFM 3.0** (`'google/timesfm-3.0-*'` ids), resolved automatically from `model_id`. Unlike TimesFM 2.5, it accepts past-only and known-future exogenous variables and exposes `device` and `predict_kwargs`. [User guide](../user_guides/foundation-forecasting-models.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New <code>[LicenseWarning]</code> in the <code>[exceptions]</code> module, raised whenever a foundation model whose pre-trained weights are released under a non-commercial license (TimesFM 3.0, Moirai-2, TabPFN-TS, TS-ICL) is loaded (deduplicated to once per session by Python's default warning filter). Suppressible like any other skforecast warning (`suppress_warnings=True` or `warnings.simplefilter`).

+ <span class="badge text-bg-api-change">API Change</span> `TimesFMAdapter` renamed to <code>[TimesFM25Adapter]</code> (`'google/timesfm-2.5-*'` ids). The adapter is reached through <code>[FoundationModel]</code>, so user code is unaffected, but forecasters pickled by earlier versions with a `TimesFMAdapter` cannot be loaded.

+ <span class="badge text-bg-api-change">API Change</span> Removed support for percentiles in the `interval` argument of the `predict_interval` method of the Forecasters and of the backtesting functions. Deprecated since 0.23.0, `interval` must now be expressed as quantiles in the 0-1 range (e.g. `interval=[0.05, 0.95]`). Passing percentiles such as `interval=[5, 95]` no longer emits a `FutureWarning` and raises a `ValueError` instead.


**Added**

+ <code>[ForecasterFoundation]</code> and <code>[FoundationModel]</code> now accept heterogeneous multi-series input: series of different lengths, a different subset of exogenous columns per series, and NaN values in the target. Every series is forecast with its own exog columns only. For backends that require identical covariate columns in a batch (Chronos-2, TS-ICL, TabICL, TimesFM 3.0), the series are grouped by their exog columns and the backend is called once per group, so the prediction of a series never depends on the exog of the other series (Chronos-2 `cross_learning` applies within each group). The new read-only attributes `supports_heterogeneous_covariates` and `supports_nan_in_series` (on `FoundationModel` and `ForecasterFoundation`, together with `supports_past_only_covariates`) expose the backend constraints. [User guide](../user_guides/foundation-forecasting-models.ipynb)

+ New <code>[TimesFM3Adapter]</code> adds support for **Google TimesFM 3.0** (`'google/timesfm-3.0-*'` ids), resolved automatically from `model_id`. Unlike TimesFM 2.5, it accepts past-only and known-future exogenous variables and exposes `device` and `predict_kwargs`. [User guide](../user_guides/foundation-forecasting-models.ipynb)

+ New <code>[LicenseWarning]</code> in the <code>[exceptions]</code> module, raised whenever a foundation model whose pre-trained weights are released under a non-commercial license (TimesFM 3.0, Moirai-2, TabPFN-TS, TS-ICL) is loaded (deduplicated to once per session by Python's default warning filter). Suppressible like any other skforecast warning (`suppress_warnings=True` or `warnings.simplefilter`).

+ <code>[ForecasterFoundation]</code> exposes the read-only attribute `allow_exog` (delegates to `estimator.allow_exog`), so the four adapter capability flags (`allow_exog`, `supports_past_only_covariates`, `supports_heterogeneous_covariates`, `supports_nan_in_series`) can be inspected on the forecaster. [User guide](../user_guides/foundation-forecasting-with-heterogeneous-series.ipynb)


**Changed**

+ <code>[FoundationModel]</code> and <code>[ForecasterFoundation]</code> now validate the columns of the future `exog` against the historical exog of each series at predict time. A future column with no historical values raises a `ValueError`. A historical column with no future values is used as a past-only covariate by the adapters that support it (Chronos-2, TS-ICL, TimesFM 3.0) and ignored with an `IgnoredArgumentWarning` by the rest (TabICL, TabPFN-TS, TFC-T0, Nori). The new read-only attribute `supports_past_only_covariates` exposes which behavior applies.

+ `TimesFMAdapter` renamed to <code>[TimesFM25Adapter]</code> (`'google/timesfm-2.5-*'` ids). The adapter is reached through <code>[FoundationModel]</code>, so user code is unaffected, but forecasters pickled by earlier versions with a `TimesFMAdapter` cannot be loaded.

+ <code>[FoundationModel]</code> `set_params` now raises a `ValueError` when the new `model_id` is served by a different adapter than the one selected at construction (or by none). Previously the id was accepted and the failure surfaced only when the weights were loaded. Create a new <code>[FoundationModel]</code> to switch model family.

+ Removed support for percentiles in the `interval` argument of the `predict_interval` method of the Forecasters and of the backtesting functions. Deprecated since 0.23.0, `interval` must now be expressed as quantiles in the 0-1 range (e.g. `interval=[0.05, 0.95]`). Passing percentiles such as `interval=[5, 95]` no longer emits a `FutureWarning` and raises a `ValueError` instead.

+ Removed support for percentiles in the `level` argument of the `predict_interval` method of the statistical estimators (<code>[Arima]</code>, <code>[Arar]</code>, <code>[Ets]</code>). Deprecated since 0.23.0, `level` must now be expressed as coverage proportions in the (0, 1] range (e.g. `level=[0.8, 0.95]`). Passing percentiles such as `level=[80, 95]` no longer emits a `FutureWarning` and raises a `ValueError` instead.


**Fixed**

+ <code>[backtesting_foundation]</code> failed or produced wrongly dated predictions when a series ended before the end of the span, contained trailing NaN inside a fold, or had exogenous variables that did not cover the whole forecast horizon (`KeyError` in the metrics or in the Chronos-2 and TS-ICL adapters, `all input arrays must have the same shape` in TimesFM 3.0). The context of every series now ends at the end of the train span of the fold, so predictions always fall inside the fold's test window; a series is predicted in a fold only if it has at least one observed value in that window and its context window is not entirely NaN (a fold where no level can be predicted is skipped with a `MissingValuesWarning`, as in `backtesting_forecaster_multiseries`); and the historical and future exog are aligned to the context and to the horizon on the backtesting path as they already were in `predict`.

+ <code>[NoriAdapter]</code> failed with `Input y contains NaN` when the context contained NaN. The rows whose target or covariates are NaN are now dropped before the in-context fit.

+ <code>[backtesting_foundation]</code> silently accepted a `levels` argument with names that are not in `series` (the unknown level received a `None` metric, or every fold was skipped with a misleading `MissingValuesWarning` when none of the levels existed). It now raises a `ValueError` naming the unknown levels, as `backtesting_forecaster_multiseries` and `bayesian_search_foundation` already did.

+ Fixed an issue in <code>[QuantileBinner]</code> where quantile interpolation could create bins that no observation falls into, so the corresponding bin was missing from the residuals dictionary of the Forecasters. This caused a `KeyError`, or the use of the residuals of a different bin, in `predict_interval`, `predict_bootstrapping` and `predict_quantiles` when `use_binned_residuals=True`.

+ Fixed an issue in <code>[ForecasterRecursiveMultiSeries]</code> where `predict_bootstrapping` used the requested number of bins instead of the number of bins actually learned by each series binner, raising a `KeyError` when any of them was reduced.

+ Fixed an issue in <code>[ForecasterRecursiveMultiSeries]</code> where `set_out_sample_residuals` built the binned residuals of `'_unknown_level'` by joining the bins of the known series, although each series has its own binner. The residuals of all series are now binned with the binner of `'_unknown_level'`, so `predict_interval`, `predict_bootstrapping` and `predict_quantiles` no longer raise a `KeyError` for unknown levels when `use_in_sample_residuals=False` and `use_binned_residuals=True`, and the residuals stored in each bin correspond to that bin.

+ Fixed an issue in <code>[crps_from_quantiles]</code> where the integration bounds were derived by scaling the extreme predicted quantiles by fixed factors (`0.9` and `1.1`). This made the score depend on the level of the series, return negative values for negative quantiles, under-penalize true values far outside the predicted quantiles, and return `0` when all predicted quantiles were `0`. The area outside the predicted quantiles is now computed analytically, so the score is translation invariant, non-negative, grows linearly with the distance when `y_true` falls outside the predicted range, and reduces to the absolute error when the predictive distribution is a point mass.


## 0.24.0 <small>Aug 24, 2026</small> { id="0.24.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> New function <code>[bayesian_search_foundation]</code> in the <code>[model_selection]</code> module to tune the inference-time configuration (e.g. `context_length`) of <code>[ForecasterFoundation]</code> models using optuna. [User guide](../user_guides/foundation-forecasting-models.ipynb#selection-of-context-length)

+ <span class="badge text-bg-feature">Feature</span> New function <code>[grid_search_equivalent_date]</code> in the <code>[model_selection]</code> module to search the best baseline configuration (`offset`, `n_offsets`, `agg_func`) of a <code>[ForecasterEquivalentDate]</code> using time series backtesting. [User guide](../user_guides/forecasting-baseline.ipynb#searching-for-the-best-configuration)

+ <span class="badge text-bg-feature">Feature</span> New <code>[NoriAdapter]</code> in the <code>foundation</code> module wrapping `Synthefy Nori`, registered under the `'Synthefy/Nori` `model_id` prefix. Supports future-known exogenous variables, arbitrary quantiles in the 0-1 range, and lazy backend import. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1252](https://github.com/skforecast/skforecast/issues/1252))

+ <span class="badge text-bg-feature">Feature</span> New <code>[TSICLAdapter]</code> in the <code>foundation</code> module wrapping `tsicl` (`TSICL`), registered under the `'taharnbl/TS-ICL'` `model_id` prefix. Supports past and future known exogenous variables, a 0.01 quantile grid in `[0.01, 0.99]`, and lazy import of the `tsicl` backend. Thanks to the [EDF Lab](https://github.com/EDF-Lab) team for contributing this adapter. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1265](https://github.com/skforecast/skforecast/pull/1265))

+ <span class="badge text-bg-feature">Feature</span> New functions <code>[winkler_score]</code> and <code>[weighted_interval_score]</code> in the <code>[metrics]</code> module to evaluate the quality of prediction intervals. The Winkler score assesses a single interval (balancing sharpness and calibration), while the Weighted Interval Score (WIS) aggregates several intervals together with the median forecast and approximates the CRPS. [User guide](../user_guides/probabilistic-forecasting-metrics.ipynb) ([#1254](https://github.com/skforecast/skforecast/pull/1254), [#1262](https://github.com/skforecast/skforecast/pull/1262))

+ <span class="badge text-bg-enhancement">Enhancement</span> Optimized the memory layout (`order='F'`) of the bootstrapping prediction matrix in <code>[ForecasterRecursive]</code>, giving a notable speed-up for CatBoost estimators.


**Added**

+ New function <code>[bayesian_search_foundation]</code> in the <code>[model_selection]</code> module to tune the inference-time configuration (e.g. `context_length`) of <code>[ForecasterFoundation]</code> models using optuna. [User guide](../user_guides/foundation-forecasting-models.ipynb#selection-of-context-length)

+ New function <code>[grid_search_equivalent_date]</code> in the <code>[model_selection]</code> module to search the best baseline configuration (`offset`, `n_offsets`, `agg_func`) of a <code>[ForecasterEquivalentDate]</code> using time series backtesting. [User guide](../user_guides/forecasting-baseline.ipynb#searching-for-the-best-configuration)

+ New <code>[NoriAdapter]</code> in the <code>foundation</code> module wrapping `Synthefy Nori`, registered under the `'Synthefy/Nori` `model_id` prefix. Supports future-known exogenous variables, arbitrary quantiles in the 0-1 range, and lazy backend import. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1252](https://github.com/skforecast/skforecast/issues/1252))

+ New <code>[TSICLAdapter]</code> in the <code>foundation</code> module wrapping `tsicl` (`TSICL`), registered under the `'taharnbl/TS-ICL'` `model_id` prefix. Supports past and future known exogenous variables, a 0.01 quantile grid in `[0.01, 0.99]`, and lazy import of the `tsicl` backend. Thanks to the [EDF Lab](https://github.com/EDF-Lab) team for contributing this adapter. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1265](https://github.com/skforecast/skforecast/pull/1265))

+ New functions <code>[winkler_score]</code> and <code>[weighted_interval_score]</code> in the <code>[metrics]</code> module to evaluate the quality of prediction intervals. The Winkler score assesses a single interval (balancing sharpness and calibration), while the Weighted Interval Score (WIS) aggregates several intervals together with the median forecast and approximates the CRPS. [User guide](../user_guides/probabilistic-forecasting-metrics.ipynb) ([#1254](https://github.com/skforecast/skforecast/pull/1254), [#1262](https://github.com/skforecast/skforecast/pull/1262))


**Changed**

+ The main branch of the repository has been renamed from `master` to `main`. All references to the default branch in CI, documentation, and test fixtures have been updated accordingly.

+ During backtesting and one-step-ahead validation of <code>[ForecasterRecursiveMultiSeries]</code>, a level is now kept whenever the estimator natively supports NaN inputs (LightGBM, XGBoost, CatBoost and scikit-learn's tree-based models: `DecisionTree`, `ExtraTree`, `ExtraTrees`, `RandomForest` and `HistGradientBoosting`) and no `differentiation` is applied. As a result, metrics may change for series with interspersed NaN values, as previously skipped levels now produce predictions. ([#1196](https://github.com/skforecast/skforecast/issues/1196), [#1260](https://github.com/skforecast/skforecast/pull/1260))

+ <code>[ForecasterDirectMultiVariate]</code> and <code>[ForecasterRnn]</code> build their predictors from every series, so no level can be dropped from the last window. Folds whose last window contains NaNs are now always predicted, and either return NaN predictions or raise, depending on the estimator. ([#1260](https://github.com/skforecast/skforecast/pull/1260))

+ Optimized the memory layout (`order='F'`) of the bootstrapping prediction matrix in <code>[ForecasterRecursive]</code>, giving a notable speed-up for CatBoost estimators. As a side effect, bootstrap prediction intervals produced by linear estimators may differ at floating-point precision (~1e-15) because BLAS summation order depends on the array memory layout.


**Fixed**

+ Fixed an issue where <code>[FoundationModel]</code> was not fully compatible with `sklearn.base.clone`. The `TimesFMAdapter`, `TabICLAdapter`, `TabPFNAdapter`, and `NoriAdapter` stored their configuration dictionaries (`forecast_config_kwargs`, `tabicl_config`, `tabpfn_model_config`, `nori_config`) as a fresh copy in `__init__`, which broke the parameter identity check performed by `clone` and raised a `RuntimeError` whenever a non-empty configuration dictionary was passed. Because <code>[ForecasterFoundation]</code> clones its estimator at construction, this also prevented building a forecaster from a `FoundationModel` configured with those settings. The configuration is now stored by reference, following the scikit-learn convention of keeping constructor parameters unchanged.

+ Fixed a misleading error raised by the `predict`, `predict_interval`, `predict_bootstrapping` and `create_predict_X` methods of <code>[ForecasterRecursiveMultiSeries]</code> when `levels` was an empty list and no `last_window` was passed. The internal length validation reported that `last_window` did not contain enough observations to generate the predictors, pointing at the wrong cause. A `ValueError` stating that no series were requested is now raised instead.



## 0.23.0 <small>Jul 8, 2026</small> { id="0.23.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> New `calendar_features` parameter in all ML Forecasters (<code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code>). Users can now pass a <code>[CalendarFeatures]</code> instance to delegate the automatic creation of calendar features (e.g. month, day of week, hour) from the datetime index to the forecaster. Calendar features are generated during both training and prediction, requiring no manual feature engineering. [User guide](../user_guides/calendar-features.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New <code>[TabPFNAdapter]</code> in the <code>foundation</code> module for zero-shot forecasting with **TabPFN-TS** (Prior Labs), registered under the `'priorlabs/tabpfn'` `model_id` prefix. The adapter supports known-future exogenous variables, arbitrary quantiles in the 0-1 range, local and cloud-API inference modes, and lazy import of the `tabpfn-time-series` backend. This brings the number of foundation model adapters available out of the box to five. Thanks to the [Prior Labs](https://priorlabs.ai) team for contributing this adapter. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1206](https://github.com/skforecast/skforecast/issues/1206), [#1213](https://github.com/skforecast/skforecast/pull/1213))

+ <span class="badge text-bg-feature">Feature</span> New <code>[T0Adapter]</code> in the <code>foundation</code> module wrapping `tfc-t0` (`T0Forecaster`), registered under the `'theforecastingcompany/t0'` `model_id` prefix. Supports future-known exogenous variables, arbitrary quantiles in the 0-1 range, and lazy backend import. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1221](https://github.com/skforecast/skforecast/issues/1221), [#1219](https://github.com/skforecast/skforecast/pull/1219))

+ <span class="badge text-bg-feature">Feature</span> New functions <code>[acf]</code>, <code>[pacf]</code> and <code>[calculate_lag_autocorrelation]</code> in the <code>[stats]</code> module. Fast ACF and PACF implementations via FFT and Levinson-Durbin, removing the dependency on `statsmodels` for autocorrelation calculations. [User guide](../user_guides/autocorrelation-and-lag-selection.ipynb)

+ <span class="badge text-bg-enhancement">Enhancement</span> Refactored the calendar feature engineering toolkit (<code>[CalendarFeatures]</code>, <code>[create_calendar_features]</code>) with new `'cyclical'`, `'onehot'`, and `'spline'` encodings, fine-grained `max_values` overrides per feature, `spline_kwargs` for spline customisation, and a `keep_original_columns` option. ISO week 53 and leap-year day-of-year 366 are now handled in a fully stateless way. An <code>[IgnoredArgumentWarning]</code> is emitted when `max_values` is passed together with `encoding='onehot'`, since onehot uses a fixed known-category set.

+ <span class="badge text-bg-enhancement">Enhancement</span> New `backend` parameter in <code>[save_forecaster]</code> and <code>[load_forecaster]</code> to select the serialization engine. In addition to the default `'joblib'`, the `'pickle'` and `'cloudpickle'` backends are now supported. The `'cloudpickle'` backend embeds custom functions (e.g. `weight_func`) and user-defined classes (e.g. `window_features`) directly in the saved file, removing the need to export them as separate `.py` files. A fourth `'skops'` backend provides a secure format that does not execute arbitrary code on load, recommended when loading files from untrusted sources; the new `trusted` parameter of <code>[load_forecaster]</code> controls which types skops is allowed to reconstruct (`False` by default, the secure setting). The `'skops'` backend is not available for `ForecasterStats`, `ForecasterRnn`, or `ForecasterFoundation`, whose underlying estimators embed objects that skops cannot serialize. On load, the backend is inferred automatically from the file extension (`.joblib`, `.pkl`/`.pickle`, `.cloudpickle`, `.skops`) when `backend` is not provided. [User guide](../user_guides/save-load-forecaster.ipynb)

+ <span class="badge text-bg-api-change">API Change</span> The `interval` argument of the `predict_interval` method of the Forecasters and of the backtesting functions is now expressed as quantiles in the 0-1 range (e.g. `interval=[0.05, 0.95]`) instead of percentiles in the 0-100 range. Passing percentiles is still supported but deprecated and emits a `FutureWarning`; support will be removed in a future version.

+ <span class="badge text-bg-api-change">API Change</span> The `level` argument of the `predict_interval` method of the statistical estimators (<code>[Arima]</code>, <code>[Arar]</code>, <code>[Ets]</code>) is now expressed as quantiles in the 0-1 range (e.g. `level=[0.05, 0.95]`) instead of percentiles in the 0-100 range. Passing percentiles is still supported but deprecated and emits a `FutureWarning`; support will be removed in a future version.

+ <span class="badge text-bg-api-change">API Change</span> <code>[select_features]</code> and <code>[select_features_multiseries]</code> now support calendar features. The `select_only` argument accepts the new value `'calendar'` (and a list combining `'autoreg'`, `'exog'` and `'calendar'`), and both functions return a fourth element, `selected_calendar_features`, with the selected calendar features at the source-feature level (e.g. `month`). Calendar features are evaluated at the encoded-column level (e.g. `month_sin`, `month_cos`) and a source feature is kept whenever at least one of its encoded columns is selected.

+ <span class="badge text-bg-fix">Fix</span> Fixed parallel execution failure in single-core environments (e.g. Docker with `cpus: '1.0'`). <code>select_n_jobs_backtesting</code> and <code>select_n_jobs_fit_forecaster</code> now fall back to `n_jobs=1` instead of `0`, which raised `ValueError` in `joblib.Parallel`. ([#1197](https://github.com/skforecast/skforecast/issues/1197))

+ <span class="badge text-bg-fix">Fix</span> Fixed <code>[TimeSeriesFold]</code> `split` to clamp the start of the last window to zero when `window_size` exceeds `initial_train_size`. Previously a small negative `iloc` start was interpreted by Python as an offset from the end of the index, producing an empty last window and a downstream `TypeError`. This was hit whenever a foundation model's `context_length` exceeded the initial train size during backtesting. ([#1213](https://github.com/skforecast/skforecast/pull/1213))

!!! warning "Serialized models incompatibility"

    Forecasters that were serialized with previous versions of skforecast are **not compatible** with version 0.23.0 due to internal changes in all Forecasters (new parameters, changes in attributes, and an optimized training pipeline). Forecasters must be **retrained** after upgrading.


**Added**

+ New `calendar_features` parameter in all ML Forecasters (<code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code>). Users can now pass a <code>[CalendarFeatures]</code> instance to delegate the automatic creation of calendar features (e.g. month, day of week, hour) from the datetime index to the forecaster. Calendar features are generated during both training and prediction, requiring no manual feature engineering. Only supported when the index of the input data is a `pandas.DatetimeIndex`. [User guide](../user_guides/calendar-features.ipynb)

+ New <code>[TabPFNAdapter]</code> in the <code>foundation</code> module wrapping `tabpfn-time-series` (`TabPFNTSPipeline`), registered under the `'priorlabs/tabpfn'` `model_id` prefix. Supports known-future exogenous variables, arbitrary quantiles in the 0-1 range, local and cloud-API inference modes, and lazy backend import. Includes a `FakeTabPFNTSPipeline` fixture and a full mock-based test suite mirroring the TabICL adapter tests. Contributed by the [Prior Labs](https://priorlabs.ai) team. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1206](https://github.com/skforecast/skforecast/issues/1206), [#1213](https://github.com/skforecast/skforecast/pull/1213))

+ New <code>[T0Adapter]</code> in the <code>foundation</code> module wrapping `tfc-t0` (`T0Forecaster`), registered under the `'theforecastingcompany/t0'` `model_id` prefix. Supports future-known exogenous variables, arbitrary quantiles in the 0-1 range, and lazy backend import. [User guide](../user_guides/foundation-forecasting-models.ipynb) ([#1221](https://github.com/skforecast/skforecast/issues/1221), [#1219](https://github.com/skforecast/skforecast/pull/1219))

+ New functions <code>[acf]</code>, <code>[pacf]</code> and <code>[calculate_lag_autocorrelation]</code> in the <code>[stats]</code> module. Fast ACF and PACF implementations via FFT and Levinson-Durbin, removing the dependency on `statsmodels` for autocorrelation calculations. [User guide](../user_guides/autocorrelation-and-lag-selection.ipynb)

+ New `backend` parameter in <code>[save_forecaster]</code> and <code>[load_forecaster]</code> to select the serialization engine. In addition to the default `'joblib'`, the `'pickle'` and `'cloudpickle'` backends are now supported. The `'cloudpickle'` backend embeds custom functions (e.g. `weight_func`) and user-defined classes (e.g. `window_features`) directly in the saved file, removing the need to export them as separate `.py` files. A fourth `'skops'` backend provides a secure format that does not execute arbitrary code on load, recommended when loading files from untrusted sources; the new `trusted` parameter of <code>[load_forecaster]</code> controls which types skops is allowed to reconstruct (`False` by default, the secure setting). The `'skops'` backend is not available for `ForecasterStats`, `ForecasterRnn`, or `ForecasterFoundation`, whose underlying estimators embed objects that skops cannot serialize. On load, the backend is inferred automatically from the file extension (`.joblib`, `.pkl`/`.pickle`, `.cloudpickle`, `.skops`) when `backend` is not provided. [User guide](../user_guides/save-load-forecaster.ipynb)

+ Added `torch 2.12` compatibility.

+ Added `matplotlib 3.11` compatibility.


**Changed**

+ The `interval` argument of the `predict_interval` method of the Forecasters and of the backtesting functions is now expressed as quantiles in the 0-1 range (e.g. `interval=[0.05, 0.95]`) instead of percentiles in the 0-100 range. Passing percentiles is still supported but deprecated and emits a `FutureWarning`; support will be removed in a future version.

+ The `level` argument of the `predict_interval` method of the statistical estimators (<code>[Arima]</code>, <code>[Arar]</code>, <code>[Ets]</code>) is now expressed as quantiles in the 0-1 range (e.g. `level=[0.05, 0.95]`) instead of percentiles in the 0-100 range. Passing percentiles is still supported but deprecated and emits a `FutureWarning`; support will be removed in a future version.

+ Refactored the calendar feature engineering toolkit (<code>[CalendarFeatures]</code>, <code>[create_calendar_features]</code>) with new `'cyclical'`, `'onehot'`, and `'spline'` encodings, fine-grained `max_values` overrides per feature, `spline_kwargs` for spline customisation, and a `keep_original_columns` option. ISO week 53 and leap-year day-of-year 366 are now handled in a fully stateless way. An <code>[IgnoredArgumentWarning]</code> is emitted when `max_values` is passed together with `encoding='onehot'`, since onehot uses a fixed known-category set.

+ <code>[select_features]</code> and <code>[select_features_multiseries]</code> now support calendar features. The `select_only` argument accepts the new value `'calendar'` (and a list combining `'autoreg'`, `'exog'` and `'calendar'`), and both functions return a fourth element, `selected_calendar_features`, with the selected calendar features at the source-feature level (e.g. `month`). Calendar features are evaluated at the encoded-column level (e.g. `month_sin`, `month_cos`) and a source feature is kept whenever at least one of its encoded columns is selected. A `ValueError` is now raised when the group(s) requested in `select_only` contain no features to evaluate.

+ <code>[calculate_distance_from_holiday]</code> moved from <code>[experimental]</code> to <code>[preprocessing]</code>. The function now accepts a `pandas.Series` or `pandas.DataFrame`, infers the time unit from the index frequency, renames its output columns to `time_to_holiday` and `time_since_holiday`, no longer mutates the input, requires `holiday_column` to be passed explicitly when `X` is a DataFrame, and emits a `UserWarning` while filling with `False` when the holiday column contains NaN values.

+ The `verbose` argument of <code>[save_forecaster]</code> now defaults to `False` (previously `True`), so saving a forecaster no longer prints its summary unless explicitly requested. `load_forecaster` is unchanged (`verbose=True`).

+ The internal preprocessing submodule was renamed from `skforecast.preprocessing.preprocessing` to `skforecast.preprocessing._preprocessing`. The public API (`from skforecast.preprocessing import …`) is unchanged; only direct imports from the submodule path are affected.

+ Removed the unused experimental `FastOrdinalEncoder`.

+ Removed `seaborn` as an optional dependency. The plotting functions in the <code>[plot]</code> module now rely only on `matplotlib`.


**Fixed**

+ Fixed parallel execution failure in single-core environments (e.g. Docker with `cpus: '1.0'`). <code>select_n_jobs_backtesting</code> and <code>select_n_jobs_fit_forecaster</code> now fall back to `n_jobs=1` instead of `0`, which raised `ValueError` in `joblib.Parallel`. ([#1197](https://github.com/skforecast/skforecast/issues/1197))

+ Fixed <code>[TimeSeriesFold]</code> `split` to clamp the start of the last window to zero when `window_size` exceeds `initial_train_size`. Previously a small negative `iloc` start was interpreted by Python as an offset from the end of the index, producing an empty last window and a downstream `TypeError`. This was hit whenever a foundation model's `context_length` exceeded the initial train size during backtesting. ([#1213](https://github.com/skforecast/skforecast/pull/1213))

+ Fix a bug in <code>[ForecasterStats]</code> where the `remove_estimators` method was not deleting the corresponding estimator parameters.


## 0.22.0 <small>Apr 23, 2026</small> { id="0.22.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> New module <code>foundation</code> for zero-shot time series forecasting using pre-trained foundation models. The module introduces <code>[FoundationModel]</code>, a scikit-learn compatible interface, and <code>[ForecasterFoundation]</code>, a high-level forecaster fully integrated with the skforecast ecosystem (backtesting, prediction intervals via native quantiles). Four adapters are included out of the box: **Chronos-2** (Amazon), **TimesFM 2.5** (Google), **Moirai-2** (Salesforce), and **TabICLv2** (Soda-Inria). Supports single-series and multi-series forecasting, exogenous variables (Chronos-2, TabICLv2), and quantile-based prediction intervals. [User guide](../user_guides/foundation-forecasting-models.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New `categorical_features` parameter in all ML Forecasters. When set to `'auto'` (default), non-numeric exogenous columns are automatically detected and encoded using an internal `OrdinalEncoder`. A list of column names can also be provided to explicitly specify which columns should be treated as categorical, including numeric columns. Native categorical support is configured automatically for compatible estimators (`LightGBM`, `CatBoost`, `XGBoost`, `HistGradientBoostingRegressor`). [User guide](../user_guides/categorical-features.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New `dropna_from_series` parameter in the <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code>. When set to `True`, rows with NaN values generated during the construction of the training matrices are dropped before fitting. This allows training forecasters with time series that contain interspersed missing values. This parameter was already available in the <code>[ForecasterRecursiveMultiSeries]</code>. [User guide](../user_guides/handling-missing-values.ipynb)

+ <span class="badge text-bg-enhancement">Enhancement</span> Optimized the training pipeline in all Forecasters eliminating unnecessary DataFrame construction and dtype casting during `fit`. The public `create_train_X_y` method continues to return pandas objects for user inspection.

+ <span class="badge text-bg-enhancement">Enhancement</span> Significantly reduced memory consumption and improved training speed in direct Forecasters (<code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code>) when using exogenous variables. Memory usage is reduced by up to **90%** and fit times improve by **1.2x–3.8x** in large-scale scenarios, enabling training with more steps and exogenous features without running into memory limitations.

+ <span class="badge text-bg-api-change">API Change</span> The `regressor` argument has been removed, deprecated in version **0.19.0**. Use the `estimator` argument instead.

+ <span class="badge text-bg-fix">Fix</span> Fixed conformal prediction intervals with `differentiation`, categorical lags in <code>[ForecasterRecursiveClassifier]</code>, and other bug fixes. See details in the "Fixed" section below.

!!! warning "Serialized models incompatibility"

    Forecasters that were serialized with previous versions of skforecast are **not compatible** with version 0.22.0 due to internal changes in all Forecasters (new parameters, changes in attributes, and an optimized training pipeline). Forecasters must be **retrained** after upgrading.


**Added**

+ New module <code>foundation</code> for zero-shot time series forecasting using pre-trained foundation models. The module introduces <code>[FoundationModel]</code>, a scikit-learn compatible interface, and <code>[ForecasterFoundation]</code>, a high-level forecaster fully integrated with the skforecast ecosystem (backtesting, prediction intervals via native quantiles). Four adapters are included out of the box: **Chronos-2** (Amazon), **TimesFM 2.5** (Google), **Moirai-2** (Salesforce), and **TabICLv2** (Soda-Inria). Supports single-series and multi-series forecasting, exogenous variables (Chronos-2, TabICLv2), and quantile-based prediction intervals. [User guide](../user_guides/foundation-forecasting-models.ipynb)

+ New `categorical_features` parameter in all ML Forecasters. When set to `'auto'` (default), non-numeric exogenous columns are automatically detected and encoded using an internal `OrdinalEncoder`. A list of column names can also be provided to explicitly specify which columns should be treated as categorical, including numeric columns. Native categorical support is configured automatically for compatible estimators (`LightGBM`, `CatBoost`, `XGBoost`, `HistGradientBoostingRegressor`). [User guide](../user_guides/categorical-features.ipynb)

+ New `dropna_from_series` parameter in the <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveClassifier]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code>. When set to `True`, rows with NaN values generated during the construction of the training matrices are dropped before fitting. This allows training forecasters with time series that contain interspersed missing values. This parameter was already available in the <code>[ForecasterRecursiveMultiSeries]</code>. [User guide](../user_guides/handling-missing-values.ipynb)

+ [Binned residuals](../user_guides/probabilistic-forecasting-bootstrapped-residuals.ipynb#intervals-conditioned-on-predicted-values-binned-residuals) are now available in the <code>[ForecasterRnn]</code>. 


**Changed**

+ The `regressor` argument has been removed, deprecated in version **0.19.0**. Use the `estimator` argument instead.

+ Optimized the training pipeline in all Forecasters eliminating unnecessary DataFrame construction and dtype casting during `fit`. The public `create_train_X_y` method continues to return pandas objects for user inspection.

+ Significantly reduced memory consumption and improved training speed in direct Forecasters (<code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code>) when using exogenous variables. Memory usage is reduced by up to 90% and fit times improve by 1.2x–3.8x in large-scale scenarios, enabling training with more steps and exogenous features without running into memory limitations.


**Fixed**

+ Fixed an issue in conformal prediction intervals (`method='conformal'`) where the correction factor was incorrectly scaled when using `differentiation`. The inverse differentiation was applied to both the point predictions and the correction factor, causing the prediction intervals to grow too fast. Affected forecasters: <code>[ForecasterRecursive]</code>, <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code>. ([#1143](https://github.com/skforecast/skforecast/pull/1143))

+ Fixed an issue in <code>[ForecasterRecursiveClassifier]</code> where the lags were not correctly passed as categorical features when using categorical exogenous variables.

+ Fixed an issue in the hyperparameter search when using a <code>[OneStepAheadFold]</code> validation. During training, the forecaster arguments `sample_weight` and `fit_kwargs` were not set correctly.

+ Fixed an issue in <code>[backtesting_forecaster_multiseries]</code> where the `tqdm` progress bar completed during data preparation instead of tracking the actual fold computation, giving the false impression that backtesting had finished.


## 0.21.0 <small>Mar 13, 2026</small> { id="0.21.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> Added **AI context files** (`llms.txt`, `llms-full.txt`) following the [llmstxt.org](https://llmstxt.org) spec, IDE integration for GitHub Copilot, Claude Code, Cursor, and Aider, and 12 modular workflow skills so that AI coding assistants can generate accurate, up-to-date skforecast code. [User guide](../quick-start/ai-assisted-forecasting.md)

+ <span class="badge text-bg-enhancement">Enhancement</span> Optimized internal prediction loops in `_recursive_predict` and `_recursive_predict_bootstrapping` for <code>[ForecasterRecursive]</code> and <code>[ForecasterRecursiveMultiSeries]</code>. Changes include vectorized lag indexing for non-contiguous lags (~50% faster with 15-20 lags), pre-computation of loop-invariant values, and reduced redundant operations. These improvements result in faster `predict` methods calls, especially in scenarios with many lags and bootstrap iterations.

+ <span class="badge text-bg-enhancement">Enhancement</span> Optimized and refactored Bayesian search functions (<code>bayesian_search_forecaster</code>, <code>bayesian_search_forecaster_multiseries</code>). Key improvements include: better default TPE sampler configuration (`multivariate=True`, `group=True`, `consider_endpoints=True`) for more effective hyperparameter optimization, caching of train/test splits in `OneStepAheadFold` to avoid redundant computation when the same lag configuration is evaluated multiple times, default `n_trials` increased from 10 to 20, and `kwargs_create_study`/`kwargs_study_optimize` defaults changed from `{}` to `None`. Additionally, the `return_best` refit summary message is now controlled by the `verbose` parameter across all search functions.

+ <span class="badge text-bg-enhancement">Enhancement</span> <code>[bayesian_search_forecaster]</code> and <code>[bayesian_search_forecaster_multiseries]</code> results DataFrame now includes a `trial_number` column, allowing users to correlate result rows with specific optuna trials via `study.trials[trial_number]`.

+ <span class="badge text-bg-api-change">API Change</span> <code>[bayesian_search_forecaster]</code> and <code>[bayesian_search_forecaster_multiseries]</code> now return the full optuna `Study` object as the second element of the tuple instead of `best_trial`. The best trial is still accessible via `study.best_trial`. This enables access to all optimization trials, optuna visualizations, and study resumption.


**Added**

+ Added machine-readable AI context files (`llms.txt`, `llms-full.txt`) following the [llmstxt.org](https://llmstxt.org) spec, automatic IDE integration (`.github/copilot-instructions.md`, `AGENTS.md`), 12 workflow skills in `skills/`, and a generation script (`tools/ai/generate_ai_context_files.py`) to keep all derived files in sync. [User guide](../quick-start/ai-assisted-forecasting.md)

+ Added <code>[TimeSeriesSplitter]</code> class to the experimental module. This class provides a flexible way to split time series data into training and testing sets while respecting temporal order and allowing for various configurations of train/test sizes, gaps, and strides ([#1117](https://github.com/skforecast/skforecast/pull/1117)).


**Changed**

+ Optimized internal prediction loops in `_recursive_predict` and `_recursive_predict_bootstrapping` for <code>[ForecasterRecursive]</code> and <code>[ForecasterRecursiveMultiSeries]</code>. Changes include vectorized lag indexing for non-contiguous lags (~50% faster with 15-20 lags), pre-computation of loop-invariant values, and reduced redundant operations. These improvements result in faster `predict` methods calls, especially in scenarios with many lags and bootstrap iterations.

+ Optimized and refactored Bayesian search functions (`bayesian_search_forecaster`, `bayesian_search_forecaster_multiseries`). Key improvements include: better default TPE sampler configuration (`multivariate=True`, `group=True`, `consider_endpoints=True`) for more effective hyperparameter optimization, caching of train/test splits in `OneStepAheadFold` to avoid redundant computation when the same lag configuration is evaluated multiple times, default `n_trials` increased from 10 to 20, and `kwargs_create_study`/`kwargs_study_optimize` defaults changed from `{}` to `None`. Additionally, the `return_best` refit summary message is now controlled by the `verbose` parameter across all search functions.

+ <code>[bayesian_search_forecaster]</code> and <code>[bayesian_search_forecaster_multiseries]</code> results DataFrame now includes a `trial_number` column, allowing users to correlate result rows with specific optuna trials via `study.trials[trial_number]`.

+ <code>[bayesian_search_forecaster]</code> and <code>[bayesian_search_forecaster_multiseries]</code> now return the full optuna `Study` object as the second element of the tuple instead of `best_trial`. The best trial is still accessible via `study.best_trial`.

+ `kwargs_read_csv` has been renamed to `kwargs_read` in the `fetch_dataset` function. The new name reflects that the keyword arguments are passed to both `pd.read_csv` and `pd.read_parquet`, depending on the dataset file type.


**Fixed**

+ Fixed an issue where using a `transformer_y` or `transformer_series` that expands the target into multiple columns (e.g., `OneHotEncoder`) produced a non-descriptive internal error. Now, a clear `ValueError` is raised explaining that transformers applied to the target series must return a single column. ([#1126](https://github.com/skforecast/skforecast/pull/1126))

+ Fixed an issue where `out_sample_residuals_` and `out_sample_residuals_by_bin_` were not reset during `fit()`, causing stale residuals from a previous model to silently persist after refitting. ([#1123](https://github.com/skforecast/skforecast/pull/1123))

+ Fixed an issue in <code>expand_index</code> where the original `RangeIndex.step` was not preserved when creating future indices. Previously, `step=1` was always assumed, which could lead to incorrect prediction indices. ([#1150](https://github.com/skforecast/skforecast/pull/1150))


## 0.20.1 <small>Feb 11, 2026</small> { id="0.20.1" }

The main changes in this release are:

+ <span class="badge text-bg-fix">Fix</span> Fixed an issue in backtesting functions where passing `interval` as a single float (e.g. `interval=0.8` for 80% coverage) was not handled correctly when `interval_method` is set to `'bootstrapping'`, causing an error during prediction interval calculation.

+ <span class="badge text-bg-fix">Fix</span> Fixed an issue in <code>[reshape_exog_long_to_dict]</code> where the `fill_value` parameter was applied to all columns, causing errors with categorical columns and silent data corruption in string columns. Now, `fill_value` is only applied to numeric columns, and non-numeric columns retain NaN in the gaps. A warning is issued to inform the user.


**Added**


**Changed**


**Fixed**

+ Fixed an issue in backtesting functions where passing `interval` as a single float (e.g. `interval=0.8` for 80% coverage) was not handled correctly when `interval_method` is set to `'bootstrapping'`, causing an error during prediction interval calculation.

+ Fixed an issue in <code>[reshape_exog_long_to_dict]</code> where the `fill_value` parameter was applied to all columns, causing errors with categorical columns and silent data corruption in string columns. Now, `fill_value` is only applied to numeric columns, and non-numeric columns retain NaN in the gaps. A warning is issued to inform the user.


## 0.20.0 <small>Feb 01, 2026</small> { id="0.20.0" }

The main changes in this release are:

+ <span class="badge text-bg-enhancement">Enhancement</span> Refactored the **bootstrapped residuals calculation** in all recursive forecasters achieving **10x speedup in the interval prediction process**. This improvement significantly reduces the time required to generate prediction intervals, enhancing overall performance and user experience.

+ <span class="badge text-bg-feature">Feature</span> New skforecast <code>[Arima]</code> class in the <code>[stats]</code> module. Native and fast Python implementation of ARIMA model for time series forecasting that follows the scikit-learn interface. [User guide](../user_guides/forecasting-sarimax-arima.ipynb)

+ <span class="badge text-bg-feature">Feature</span> <code>[ForecasterStats]</code> now supports multiple estimators (<code>[Sarimax]</code>, <code>[Arima]</code>, <code>[Arar]</code>, <code>[Ets]</code>), enabling users to fit, predict, and compare several statistical models simultaneously in a unified workflow.

+ <span class="badge text-bg-feature">Feature</span> Added parameter `max_out_of_range_proportion` to <code>[PopulationDriftDetector]</code> to set the maximum allowed proportion of out-of-range observations (for numeric features) before triggering drift detection. [User guide](../user_guides/drift-detection.ipynb)

+ <span class="badge text-bg-api-change">API Change</span> <code>[ForecasterSarimax]</code> has been removed, deprecated in version **0.19.0**. Use the new <code>[ForecasterStats]</code> class in the <code>[recursive]</code> module, which offers enhanced capabilities and flexibility for statistical time series forecasting.


**Added**

+ Support for `Python 3.14`.

+ New skforecast <code>[Arima]</code> class in the <code>[stats]</code> module. Native and fast Python implementation of ARIMA model for time series forecasting that follows the scikit-learn interface. [User guide](../user_guides/forecasting-sarimax-arima.ipynb)

+ <code>[ForecasterStats]</code> now supports multiple estimators (<code>[Sarimax]</code>, <code>[Arima]</code>, <code>[Arar]</code>, <code>[Ets]</code>), enabling users to fit, predict, and compare several statistical models simultaneously in a unified workflow.

+ New argument `freeze_params` in the [backtesting_stats] function to allow freezing the parameters of the statistical models during backtesting. When set to `True`, the models will use the parameters obtained from the initial fit throughout the backtesting process, rather than re-estimating them at each step.

+ Introduced vectorized `_recursive_predict_bootstrapping` methods in <code>[ForecasterRecursive]</code> and <code>[ForecasterRecursiveMultiSeries]</code> that predict all bootstrap samples in a single batch per step instead of looping over bootstrap iterations. This achieves significant speedup in the interval prediction process.

+ Added <code>_transform_vectorized</code> method to <code>[RollingFeatures]</code> for faster computation of vectorizable statistics.
  
+ Implemented caching in <code>[ForecasterDirect]</code> to avoid repeated computation of column indices and names during backtesting.
  
+ Optimized array operations in <code>[ForecasterDirectMultiVariate]</code> and <code>[ForecasterDirect]</code> to reduce memory allocations.

+ Added parameter `max_out_of_range_proportion` to <code>[PopulationDriftDetector]</code> to set the maximum allowed proportion of out-of-range observations (for numeric features) before triggering drift detection.

+ Introduced optimized prediction paths for linear models (using numpy dot product), LightGBM (using booster API), and XGBoost (using inplace_predict)


**Changed**

+ [ForecasterSarimax] has been removed, deprecated in version 0.19.0. Use the new [ForecasterStats] class in the [recursive] module, which offers enhanced capabilities and flexibility for statistical time series forecasting.

+ Removed residual handling from `_recursive_predict` methods, separating bootstrap logic into dedicated methods.

+ `suppress_warnings_fit` parameter in <code>[backtesting_stats]</code> function has been replaced with `suppress_warnings` to control the display of skforecast warnings during the entire backtesting process.


**Fixed**

+ Fixed an issue in <code>[QuantileBinner]</code> where duplicate bin edges caused by repeated values in the data led to non-consecutive bin indices. This caused errors in `predict_bootstrapping` when using binned residuals. The fix removes duplicate edges and ensures bins are always numbered consecutively from 0 to `n_bins_-1`. A warning is now issued when the number of bins is reduced.


## 0.19.1 <small>Dec 10, 2025</small> { id="0.19.1" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> Enabled thresholds based on standard deviations in the <code>[PopulationDriftDetector]</code> class. Now, users can specify thresholds using standard deviations from the mean, allowing for more flexible and statistically grounded drift detection. This is now the default behavior when thresholds are not explicitly provided. ([#1080](https://github.com/skforecast/skforecast/issues/1080))

+ <span class="badge text-bg-fix">Fix</span> Fixed an issue that prevented using Forecasters created in past versions of the library after loading them with <code>[load_forecaster]</code>. The problem occurred with the introduction of the `estimator` parameter in version `0.19.0`, which replaced the previous `regressor` parameter. This fix ensures that Forecasters saved with versions prior to `0.19.0` can be loaded and used without any issues. ([#1079](https://github.com/skforecast/skforecast/issues/1079))


**Added**

+ Enabled thresholds based on standard deviations in the <code>[PopulationDriftDetector]</code> class. Now, users can specify thresholds using standard deviations from the mean, allowing for more flexible and statistically grounded drift detection. This is now the default behavior when thresholds are not explicitly provided. ([#1080](https://github.com/skforecast/skforecast/issues/1080))


**Changed**

+ Include argument `suppress_warnings` in <code>[save_forecaster]</code> and <code>[load_forecaster]</code> functions to control the display of skforecast warnings during the save and load processes. If `suppress_warnings` is set to `True`, skforecast warnings will be suppressed. See skforecast.exceptions.warn_skforecast_categories for more information.


**Fixed**

+ Fixed an issue that prevented using Forecasters created in past versions of the library after loading them with <code>[load_forecaster]</code>. The problem occurred with the introduction of the `estimator` parameter in version `0.19.0`, which replaced the previous `regressor` parameter. This fix ensures that Forecasters saved with versions prior to `0.19.0` can be loaded and used without any issues. ([#1079](https://github.com/skforecast/skforecast/issues/1079))


## 0.19.0 <small>Nov 28, 2025</small> { id="0.19.0" }

The main changes in this release are:

+ <span class="badge text-bg-api-change">API Change</span> Parameter and attribute `regressor` has been deprecated in favor of `estimator` in all Forecasters and will be removed in future releases to align with scikit-learn terminology. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ <span class="badge text-bg-feature">Feature</span> New class <code>[ForecasterRecursiveClassifier]</code> in the <code>[recursive]</code> module. This forecaster is designed to handle time series data where the target variable is categorical, enabling the prediction of future class labels based on historical patterns. [User guide](../user_guides/autoregressive-classification-forecasting.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New class <code>[PopulationDriftDetector]</code> in the <code>[drift_detection]</code> module to detect population drift between reference and new data. Suitable to detect when forecasting models need to be retrained due to changes in the data distribution. It supports both target and exogenous variables, in single and multiseries forecasting. [User guide](../user_guides/drift-detection.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New module <code>[stats]</code>. This module contains statistical models for time series forecasting that follows the scikit-learn interface. [User guide](../user_guides/forecasting-sarimax-arima.ipynb)

+ <span class="badge text-bg-feature">Feature</span> New class <code>[Arar]</code> in the <code>[stats]</code> module. This class implements ARAR algorithm, a forecasting method that combines a "memory shortening" transformation with an autoregressive (AR) model. [User guide](../user_guides/forecasting-arar.ipynb)

+ <span class="badge text-bg-api-change">API Change</span> Class <code>[Sarimax]</code> has been moved to the new <code>[stats]</code> module. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ <span class="badge text-bg-api-change">API Change</span> Class <code>[ForecasterSarimax]</code> has been deprecated in favor of the new <code>[ForecasterStats]</code> model in the <code>[recursive]</code> module. The new forecaster is compatible with a broader range of statistical models such as: sarimax, arima, arar and ets. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ <span class="badge text-bg-fix">Fix</span> Fixed an issue that prevented using indices with frequencies containing metadata (e.g., `CustomBusinessDay`, `CustomBusinessHour`, or holiday/weekmask variants). The library now preserves full frequency metadata by using `freq` instead of `freqstr`, ensuring correct alignment and compatibility with custom date offsets. ([#1051](https://github.com/skforecast/skforecast/issues/1051))


**Added**

+ New class <code>[ForecasterRecursiveClassifier]</code> in the <code>[recursive]</code> module. This forecaster is designed to handle time series data where the target variable is categorical, enabling the prediction of future class labels based on historical patterns.

+ New class <code>[PopulationDriftDetector]</code> in the <code>[drift_detection]</code> module to detect population drift between reference and new data. Suitable to detect when forecasting models need to be retrained due to changes in the data distribution. It supports both target and exogenous variables, in single and multiseries forecasting.

+ New module <code>[stats]</code>. This module contains statistical models for time series forecasting that follows the scikit-learn interface.

+ New class <code>[Arar]</code> in the <code>[stats]</code> module. This class implements ARAR algorithm, a forecasting method that combines a "memory shortening" transformation with an autoregressive (AR) model.

+ New function <code>[reshape_series_exog_dict_to_long]</code> in the <code>[preprocessing]</code> module to reshape series and exogenous variables from a dictionary format into a long-format pandas DataFrame with a MultiIndex. The first level of the index is the series name, and the second level is the time index.

+ Added dataset `vic_electricity_classification` to the <code>[datasets]</code> module. It contains hourly electricity consumption data for households in Victoria, Australia, classified into three categories: 'low', 'medium' and 'high' according to the 20th and 80th percentiles.


**Changed**

+ Deprecated support for `Python 3.9`.

+ Parameter `regressor` has been deprecated in favor of `estimator` in all Forecasters and will be removed in future releases to align with scikit-learn terminology. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ Class <code>[Sarimax]</code> has been moved to the new <code>[stats]</code> module. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ Class <code>[ForecasterSarimax]</code> has been deprecated in favor of the new <code>[ForecasterStats]</code> model in the <code>[recursive]</code> module. The new forecaster is compatible with a broader range of statistical models such as: sarimax, arima, arar and ets. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.


**Fixed**

+ Fixed an issue that prevented using indices with frequencies containing metadata (e.g., `CustomBusinessDay`, `CustomBusinessHour`, or holiday/weekmask variants). The library now preserves full frequency metadata by using `freq` instead of `freqstr`, ensuring correct alignment and compatibility with custom date offsets. ([#1051](https://github.com/skforecast/skforecast/issues/1051))


## 0.18.0 <small>Sep 22, 2025</small> { id="0.18.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> New parameter `fold_stride` in <code>[TimeSeriesFold]</code>. This parameter controls how the start of the test set [advances between consecutive folds](../user_guides/backtesting.ipynb#backtesting-with-fold-stride) during the <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code> and <code>[backtesting_sarimax]</code> functions. By default, `fold_stride` is equal to `steps`, which means that the test sets do not overlap and there are no gaps between them. However, if `fold_stride` is set to a value less than `steps`, the test sets will overlap, resulting in multiple forecasts for the same observations. Conversely, if `fold_stride` is set to a value greater than `steps`, gaps will be left between consecutive test sets. ([#764](https://github.com/skforecast/skforecast/issues/764))

+ <span class="badge text-bg-feature">Feature</span> Added module <code>[drift_detection]</code> with class <code>[RangeDriftDetector]</code> to [detect out-of-range values](../user_guides/drift-detection.ipynb) in both target and exogenous variables during prediction. This lightweight detector checks whether new observations fall outside the ranges seen during training, making it suitable for real-time and production environments. It supports both global exogenous variables and series-specific exogenous variables in multiseries forecasting.

+ <span class="badge text-bg-feature">Feature</span> New function <code>[backtesting_gif_creator]</code> in the <code>[plot]</code> module to [create a gif](../user_guides/backtesting.ipynb#create-your-own-backtesting-gif) that visualizes the backtesting process. 

+ <span class="badge text-bg-feature">Feature</span> New function <code>[show_datasets_info]</code> to display information about all [available datasets](../user_guides/datasets.ipynb).

+ <span class="badge text-bg-feature">Feature</span> New attribute `__skforecast_tags__` and public method `get_tags()` in all forecasters which provide metadata about the forecaster, such as its capabilities and limitations. This attribute can be useful for [introspection and understanding the behavior](../quick-start/forecaster-attributes.ipynb#skforecast-tags) of different forecasters.

+ <span class="badge text-bg-api-change">API Change</span> Backtesting functions output DataFrame now includes a `fold` column to identify the fold number of each prediction.

+ <span class="badge text-bg-fix">Fix</span> Fixed a bug that caused the gap to not be applied correctly in the <code>[backtesting_forecaster_multiseries]</code> function. ([#1028](https://github.com/skforecast/skforecast/issues/1028))

+ <span class="badge text-bg-fix">Fix</span> Fixed a bug that prevented the `CatBoostRegressor` from working with the <code>[ForecasterRecursiveMultiSeries]</code>. ([#1039](https://github.com/skforecast/skforecast/issues/1039))


**Added**

+ New parameter `fold_stride` in <code>[TimeSeriesFold]</code>. This parameter controls how the start of the test set [advances between consecutive folds](../user_guides/backtesting.ipynb#backtesting-with-fold-stride) during the <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code> and <code>[backtesting_sarimax]</code> functions. By default, `fold_stride` is equal to `steps`, which means that the test sets do not overlap and there are no gaps between them. However, if `fold_stride` is set to a value less than `steps`, the test sets will overlap, resulting in multiple forecasts for the same observations. Conversely, if `fold_stride` is set to a value greater than `steps`, gaps will be left between consecutive test sets. ([#764](https://github.com/skforecast/skforecast/issues/764))

+ Added module <code>[drift_detection]</code> with class <code>[RangeDriftDetector]</code> to [detect out-of-range values](../user_guides/drift-detection.ipynb) in both target and exogenous variables during prediction. This lightweight detector checks whether new observations fall outside the ranges seen during training, making it suitable for real-time and production environments. It supports both global exogenous variables and series-specific exogenous variables in multiseries forecasting.

+ New function <code>[backtesting_gif_creator]</code> in the <code>[plot]</code> module to [create a gif](../user_guides/backtesting.ipynb#create-your-own-backtesting-gif) that visualizes the backtesting process.

+ New function <code>[show_datasets_info]</code> to display information about all [available datasets](../user_guides/datasets.ipynb).

+ New attribute `__skforecast_tags__` and public method `get_tags()` in all forecasters which provide metadata about the forecaster, such as its capabilities and limitations. This attribute can be useful for [introspection and understanding the behavior](../quick-start/forecaster-attributes.ipynb#skforecast-tags) of different forecasters.


**Changed**

+ Backtesting functions output DataFrame now includes a `fold` column to identify the fold number of each prediction.


**Fixed**

+ Fixed a bug that caused the gap to not be applied correctly in the <code>[backtesting_forecaster_multiseries]</code> function. ([#1028](https://github.com/skforecast/skforecast/issues/1028))

+ Fixed a bug that prevented the `CatBoostRegressor` from working with the <code>[ForecasterRecursiveMultiSeries]</code>. ([#1039](https://github.com/skforecast/skforecast/issues/1039))


## 0.17.0 <small>Aug 11, 2025</small> { id="0.17.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> <code>[ForecasterEquivalentDate]</code> can now predict intervals using the conformal prediction framework.

+ <span class="badge text-bg-feature">Feature</span> Created module <code>[experimental]</code>, this module contains experimental features that are not yet fully tested or may change in future releases.

+ <span class="badge text-bg-enhancement">Enhancement</span> The <code>[ForecasterRnn]</code> and the function <code>[create_and_compile_model]</code> have been refactored to allow for the inclusion of exogenous variables. The forecaster can also make interval predictions using the conformal prediction framework.

+ <span class="badge text-bg-api-change">API Change</span> Input data passed to all functions/classes must have either a pandas `RangeIndex` or `DatetimeIndex`. Previously, if the input did not meet this condition, a `RangeIndex` starting at 0 was automatically generated. This behavior has been removed to ensure consistent and explicit handling of input data.

+ <span class="badge text-bg-api-change">API Change</span> <code>[ForecasterRecursiveMultiSeries]</code> now accepts three input types for the `series` data: a wide-format DataFrame, where each column corresponds to a different time series; a long-format DataFrame with a MultiIndex, where the first level indicates the series name and the second level is the time index; or a dictionary with series names as keys and pandas `Series` as values.

+ <span class="badge text-bg-api-change">API Change</span> <code>[ForecasterRecursiveMultiSeries]</code> now accepts `exog` input as a wide-format DataFrame, where each column corresponds to a different exogenous variable; a long-format DataFrame with a MultiIndex, where the first level indicates the series name to which it belongs and the second level is the time index; or a dictionary with series names as keys and pandas `Series` or `DataFrames` as values.

+ <span class="badge text-bg-api-change">API Change</span> The functions `series_long_to_dict` and `exog_long_to_dict` have been renamed to <code>[reshape_series_long_to_dict]</code> and <code>[reshape_exog_long_to_dict]</code> in the <code>[preprocessing]</code> module.
  
+ <span class="badge text-bg-fix">Fix</span> A bug that prevented the use of `initial_train_size` as a date with the <code>[OneStepAheadFold]</code> during the hyperparameter search has been fixed.

+ <span class="badge text-bg-fix">Fix</span> A bug that caused the data types to be set incorrectly when creating the predicting matrix with the `create_predict_X` method or when `return_predictors=True` in the <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> functions has been fixed. The dtypes of the predictors are now set to match those of the training data.

+ <span class="badge text-bg-fix">Fix</span> A bug that prevented the use of a `pd.RangeIndex` with the <code>[OneStepAheadFold]</code> during the hyperparameter search has been fixed.


**Added**

+ Added attribute `exog_dtypes_out_` in all forecasters to store the data types of the exogenous variables used in training after the transformation applied by `transformer_exog`. If `transformer_exog` is not used, it is equal to `exog_dtypes_in_`.

+ Added function <code>[reshape_series_wide_to_long]</code> in the <code>[preprocessing]</code> module. This function reshapes a wide-format DataFrame where each column corresponds to a series into a long-format DataFrame with with a MultiIndex. The first level of the index is the series name and the second level is the time index.

+ Added metric <code>[symmetric_mean_absolute_percentage_error]</code> in the <code>[metrics]</code> module. This metric calculates the symmetric mean absolute percentage error (SMAPE) between the true values and the predicted values.

+ <code>[ForecasterEquivalentDate]</code> can now predict intervals using the conformal prediction framework.

+ Created module <code>[experimental]</code>, this module contains experimental features that are not yet fully tested or may change in future releases.

+ Include function <code>[calculate_distance_from_holiday]</code> in the <code>[experimental]</code> module. It calculates the number of days to the next holiday and the number of days since the last holiday in a DataFrame with a date column.

+ The <code>[ForecasterRnn]</code> and the function <code>[create_and_compile_model]</code> now support the inclusion of exogenous variables.

+ Added method `predict_interval` to the <code>[ForecasterRnn]</code> using the conformal prediction framework.


**Changed**

+ Input data passed to all functions/classes must have either a pandas `RangeIndex` or `DatetimeIndex`. Previously, if the input did not meet this condition, a `RangeIndex` starting at 0 was automatically generated. This behavior has been removed to ensure consistent and explicit handling of input data.

+ <code>[ForecasterRecursiveMultiSeries]</code> now accepts three input types for the series data: a wide-format DataFrame, where each column corresponds to a different time series; a long-format DataFrame with a MultiIndex, where the first level indicates the series name and the second level is the time index; or a dictionary with series names as keys and pandas Series as values.

+ <code>[ForecasterRecursiveMultiSeries]</code> now accepts `exog` input as a wide-format DataFrame, where each column corresponds to a different exogenous variable; a long-format DataFrame with a MultiIndex, where the first level indicates the series name to which it belongs and the second level is the time index; or a dictionary with series names as keys and pandas `Series` or `DataFrames` as values.

+ When predicting, <code>[ForecasterRecursiveMultiSeries]</code> does not require the exog input to have the same type as the one used during training.

+ Function `series_long_to_dict` renamed to <code>[reshape_series_long_to_dict]</code> in the <code>[preprocessing]</code> module. This function reshapes a long-format DataFrame with time series data into a dictionary format where each entry corresponds to a series.
  
+ Function `exog_long_to_dict` renamed to <code>[reshape_exog_long_to_dict]</code> in the <code>[preprocessing]</code> module. This function reshapes a long-format DataFrame with exogenous variables into a dictionary format where each entry corresponds to the exogenous variables of a series.

+ The <code>[create_and_compile_model]</code> function has been refactored. All arguments related with layers and compilation are now passed as a dictionary using the following arguments: `recurrent_layers_kwargs`, `dense_layers_kwargs`, `output_dense_layer_kwargs`, and `compile_kwargs`.

+ The arguments `lags` and `steps` were removed from the <code>[ForecasterRnn]</code> initialization. These arguments are now inferred from the estimator architecture.

+ Remove `preprocess_y`, `preprocess_last_window` and `preprocess_exog` in favor of `check_extract_values_and_index` in the <code>[utils]</code> module. This function checks if the index is a pandas `DatetimeIndex` or `RangeIndex` and extracts the values and index accordingly.


**Fixed**

+ A bug that prevented the use of `initial_train_size` as a date with the <code>[OneStepAheadFold]</code> during the hyperparameter search has been fixed.

+ A bug that caused the data types to be set incorrectly when creating the predicting matrix with the `create_predict_X` method or when `return_predictors=True` in the <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> functions has been fixed. The dtypes of the predictors are now set to match those of the training data.

+ A bug that prevented the use of a `pd.RangeIndex` with the <code>[OneStepAheadFold]</code> during the hyperparameter search has been fixed.


## 0.16.0 <small>May 01, 2025</small> { id="0.16.0" }

The main changes in this release are:

+ <span class="badge text-bg-enhancement">Enhancement</span> Refactored the internal codebase of all forecasters to enhance performance, primarily by replacing pandas DataFrames with more efficient NumPy arrays.


**Added**

+ Function `set_cpu_gpu_device()` in the <code>[utils]</code> module to set the device of the estimator to 'cpu' or 'gpu'. It is used to ensure that the recursive prediction is done in cpu even if the estimator is set to 'gpu'. This allows to avoid the bottleneck of the recursive prediction when using a gpu. Only applied to recursive forecasters when the estimator is a `XGBoost`, `LightGBM` or `CatBoost` model.

+ Added `series_name_in_` attribute in single series forecasters to store the name of the series used to fit the forecaster.

+ Added argument `return_predictors` to <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> to return the predictors generated during the backtesting process along with the predictions.


**Changed**

+ Refactored the internal codebase of all forecasters to enhance performance, primarily by replacing pandas DataFrames with more efficient NumPy arrays.

+ In-sample residuals in direct forecasters has been simplified.

+ The method `create_predict_X` in the <code>[ForecasterRecursiveMultiSeries]</code> now returns a long-format DataFrame with the predictors. The columns are `level` and one column for each predictor. The index is the same as the prediction index.

+ The method `create_predict_X` in the <code>[ForecasterDirectMultiVariate]</code> now includes the `level` column in the returned DataFrame. The columns are `level` and one column for each predictor. The index is the same as the prediction index.


**Fixed**


## 0.15.1 <small>Mar 18, 2025</small> { id="0.15.1" }

+ <span class="badge text-bg-fix">Fix</span> Minor release to fix a bug when importing module `skforecast.sarimax`.


**Added**


**Changed**


**Fixed**

+ Fixed import error when importing the `skforecast.sarimax` module.


## 0.15.0 <small>Mar 10, 2025</small> { id="0.15.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> Added [conformal framework for probabilistic forecasting](../user_guides/probabilistic-forecasting-conformal-prediction.ipynb). Generate prediction intervals using the [conformal prediction split method](https://mapie.readthedocs.io/en/stable/content/conformal-prediction/regression/#2-the-split-method).

+ <span class="badge text-bg-feature">Feature</span> [Binned residuals](../user_guides/probabilistic-forecasting-bootstrapped-residuals.ipynb#intervals-conditioned-on-predicted-values-binned-residuals) are now available in the <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> forecasters. 

+ <span class="badge text-bg-feature">Feature</span> New class <code>[ConformalIntervalCalibrator]</code> to perform [conformal calibration](../user_guides/probabilistic-forecasting-conformal-calibration.ipynb). This class is used to calibrate the prediction intervals using the conformal prediction framework.

+ <span class="badge text-bg-api-change">API Change</span> Probabilistic predictions in <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> are now returned as a long format DataFrame.

+ <span class="badge text-bg-api-change">API Change</span> Fit argument `store_in_sample_residuals` has changed default value to `False`. This means in-sample residuals are not stored by default. To store them, call new method `set_in_sample_residuals` after fitting the forecaster using the same training data. 


**Added**

+ Support for `Python 3.13`.

+ Added `rich>=13.9.4` library as hard dependence.

+ New argument `method  = 'conformal'` in `predict_interval` method or `interval_method = 'conformal'` in backtesting functions to use the conformal prediction framework.

+ New class <code>[ConformalIntervalCalibrator]</code> to perform conformal calibration. This class is used to calibrate the prediction intervals using the conformal prediction framework.

+ Binned residuals are now available in the <code>[ForecasterRecursiveMultiSeries]</code>, <code>[ForecasterDirect]</code> and <code>[ForecasterDirectMultiVariate]</code> forecasters. 

+ New method `set_in_sample_residuals` to store the in-sample residuals after fitting the forecaster using the same training data.

+ Functions `crps_from_predictions` and `crps_from_quantiles` in module `metrics` to calculate the Continuous Ranked Probability Score (CRPS).

+ Function `calculate_coverage` in module `metrics` to calculate the coverage of the predicted intervals.

+ The `differentiation` argument in <code>[ForecasterRecursiveMultiSeries]</code> can now be a dict to [differentiate each series independently](../user_guides/independent-multi-time-series-forecasting.ipynb#differentiation). This is useful if the user wants to differentiate each series with a different order or not differentiate some of them.

+ Added statistic `ewm` (exponential weighted mean) in <code>[RollingFeatures]</code>. Alpha can be specified using the new argument `kwargs_stats`, default `{'ewm': {'alpha': 0.3}}`.

+ Added method `_repr_html_` to <code>[ForecasterSarimax]</code>, <code>[TimeSeriesFold]</code> and <code>[OneStepAheadFold]</code> to display the object in HTML format.

+ Added argument `consolidate_dtypes` in <code>[exog_long_to_dict]</code> function to ensure that the data types of the exogenous variables are consistent across all series when `np.nan` values are added and integer columns are converted to float.

+ Added <code>[calculate_lag_autocorrelation]</code> function to the <code>[plot]</code> module to calculate the autocorrelation and partial autocorrelation of a time series.

+ Added datasets `m5`, `ett_m1`, `ett_m2`, `ett_m2_extended` and `expenditures_australia` and `public_transport_madrid` to the <code>[datasets]</code> module.

+ Added function `create_mean_pinball_loss` in the <code>[metrics]</code> module to create a function to calculate the mean pinball loss for a given quantile.

+ Added function `check_one_step_ahead_input` to check the input data when using a <code>[OneStepAheadFold]</code> in the <code>[model_selection]</code> functions.

+ Function `set_warnings_style` in the <code>[exceptions]</code> module to set the style of the skforecast warnings issued by the library.


**Changed**

+ <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> forecasters use conformal prediction framework as default for probabilistic forecasting, `method = 'conformal'` in `predict_interval` method.

+ <code>[backtesting_forecaster_multiseries]</code> uses conformal prediction framework as default for probabilistic forecasting, `interval_method = 'conformal'`.

+ <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code> use binned residuals as default for probabilistic forecasting, `use_binned_residuals = True`.

+ Fit argument `store_in_sample_residuals` has changed default value to `False`. This means in-sample residuals are not stored by default. To store them, call new method `set_in_sample_residuals` after fitting the forecaster using the same training data. 

+ Predictions from `predict_bootstrapping` in <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> are now returned as a long format DataFrame with the bootstrapping predictions. The columns are `level`, `pred_boot_0`, `pred_boot_1`, ..., `pred_boot_n_boot`.

+ Predictions from `predict_interval` in <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> are now returned as long format DataFrame with the predictions and the lower and upper bounds of the estimated interval. The columns are `level`, `pred`, `lower_bound`, `upper_bound`.

+ Predictions from `predict_quantiles` in <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> are now returned as long format DataFrame with the quantiles predicted by the forecaster. For example, if `quantiles = [0.05, 0.5, 0.95]`, the columns are `level`, `q_0.05`, `q_0.5`, `q_0.95`.

+ Predictions from `predict_dist` in <code>[ForecasterRecursiveMultiSeries]</code> and <code>[ForecasterDirectMultiVariate]</code> are now returned as long format DataFrame with the parameters of the fitted distribution for each step. The columns are `level`, `param_0`, `param_1`, ..., `param_n`, where `param_i` are the parameters of the distribution.

+ <code>[ForecasterAutoregCustom]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code> has been deleted (deprecated since skforecast 0.14.0). Window features can be added using the `window_features` argument in the <code>[ForecasterRecursive]</code>, <code>[ForecasterDirect]</code>, <code>[ForecasterDirectMultiVariate]</code> and <code>[ForecasterRecursiveMultiSeries]</code>.

+ Argument `dropna` in <code>[exog_long_to_dict]</code> function has been renamed to `drop_all_nan_cols`.

+ Argument `initial_train_size` can be a `str` or a `pandas datetime` in <code>[TimeSeriesFold]</code> and <code>[OneStepAheadFold]</code>. If so, the cv object will use the specified date to split the data. (contribution by [@g-rubio](https://github.com/g-rubio) [#898](https://github.com/skforecast/skforecast/pull/898)).

+ `set_dark_theme` background color changed to `#001633` to improve readability.


**Fixed**

+ Now <code>[ForecasterRecursiveMultiSeries]</code> can be saved correctly when `weight_func` is a `dict` with `None` for any series. It now use the method `_weight_func_all_1` to create the weight function for these series.

+ Fix `transform_numpy` function in the <code>[utils]</code> module to work when transformers output in `scikit-learn` is `set_output(transform='pandas')`.


## 0.14.0 <small>Nov 11, 2024</small> { id="0.14.0" }

The main changes in this release are:

This release has undergone a major refactoring to improve the performance of the library. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ <span class="badge text-bg-feature">Feature</span> Window features can be added to the training matrix using the `window_features` argument in all forecasters. You can use the <code>[RollingFeatures]</code> class to create these features or create your own object. [Create window and custom features](../user_guides/window-features-and-custom-features.ipynb).

+ <span class="badge text-bg-feature">Feature</span> <code>[model_selection]</code> functions now have a new argument `cv`. This argument expect an object of type <code>[TimeSeriesFold]</code> ([backtesting](../user_guides/backtesting.ipynb)) or <code>[OneStepAheadFold]</code> which allows to define the validation strategy using the arguments `initial_train_size`, `steps`, `gap`, `refit`, `fixed_train_size`, `skip_folds` and `allow_incomplete_folds`.

+ <span class="badge text-bg-feature">Feature</span> Hyperparameter search now allows to follow a [one-step-ahead validation strategy](../user_guides/hyperparameter-tuning-and-lags-selection.ipynb#one-step-ahead-validation) using a <code>[OneStepAheadFold]</code> as `cv` argument in the <code>[model_selection]</code> functions.

+ <span class="badge text-bg-enhancement">Enhancement</span> Refactor the prediction process in <code>[ForecasterRecursiveMultiSeries]</code> to improve performance when predicting multiple series.

+ <span class="badge text-bg-enhancement">Enhancement</span> The bootstrapping process in the `predict_bootstrapping` method of all forecasters has been optimized to improve performance. This may result in slightly different results when using the same seed as in previous versions.

+ <span class="badge text-bg-enhancement">Enhancement</span> Exogenous variables can be added to the training matrix if they do not contain the first window size observations. This is useful when exogenous variables are not available in early historical data. Visit the [exogenous variables](../user_guides/exogenous-variables.ipynb#handling-missing-exogenous-data-in-initial-training-periods) section for more information.

+ <span class="badge text-bg-api-change">API Change</span> Package structure has been changed to improve code organization. The forecasters have been grouped into the `recursive`, `direct` amd `deep_learning` modules. Visit the [migration guide](../user_guides/migration-guide.ipynb) section for more information.

+ <span class="badge text-bg-api-change">API Change</span> <code>[ForecasterAutoregCustom]</code> has been deprecated. [Window features](../user_guides/window-features-and-custom-features.ipynb) can be added using the `window_features` argument in the <code>[ForecasterRecursive]</code>.

+ <span class="badge text-bg-api-change">API Change</span> Refactor the `set_out_sample_residuals` method in all forecasters, it now expects `y_true` and `y_pred` as arguments instead of `residuals`. This method is used to store the residuals of the out-of-sample predictions.

+ <span class="badge text-bg-api-change">API Change</span> The `pmdarima.ARIMA` estimator is no longer supported by the <code>[ForecasterSarimax]</code>. You can use the skforecast <code>[Sarimax]</code> model or, to continue using it, use skforecast 0.13.0 or lower.

+ <span class="badge text-bg-fix">Fix</span> Fixed a bug where the `create_predict_X` method in recursive Forecasters did not correctly generate the matrix correctly when using transformations and/or differentiations


**Added**

+ Added `numba>=0.59` as hard dependency.

+ Added `window_features` argument to all forecasters. This argument allows the user to add window features to the training matrix. See <code>[RollingFeatures]</code>.

+ Hyperparameter search now allows to follow a one-step-ahead validation strategy using a <code>[OneStepAheadFold]</code> as `cv` argument in the <code>[model_selection]</code> functions.

+ Differentiation has been extended to all forecasters. The `differentiation` argument has been added to all forecasters to model the n-order differentiated time series.

+ Create `transform_numpy` function in the <code>[utils]</code> module to carry out the transformation of the modeled time series and exogenous variables as numpy arrays.

+ `random_state` argument in the `fit` method of <code>[ForecasterRecursive]</code> to set a seed for the random generator so that the stored sample residuals are always deterministic.

+ New private method `_train_test_split_one_step_ahead` in all forecasters.

+ New private function `_calculate_metrics_one_step_ahead` to <code>[model_selection]</code> module to calculate the metrics when predicting one step ahead.

+ The `steps` argument in the predict method of the <code>[ForecasterRecursive]</code> can now be a str or a pandas datetime. If so, the method will predict up to the specified date. (contribution by [@imMoya](https://github.com/imMoya) [#811](https://github.com/skforecast/skforecast/pull/811)).

+ Exogenous variables can be added to the training matrix if they do not contain the first window size observations. This is useful when exogenous variables are not available in early historical data.

+ Added support for different activation functions in the <code>[create_and_compile_model]</code> function. (contribution by [@pablorodriper](https://github.com/pablorodriper) [#824](https://github.com/skforecast/skforecast/pull/824)).


**Changed**

+ <code>[ForecasterAutoregCustom]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code> has been deprecated. Window features can be added using the `window_features` argument in the <code>[ForecasterRecursive]</code> and <code>[ForecasterRecursiveMultiSeries]</code>.

+ Refactor `recursive_predict` in <code>[ForecasterRecursiveMultiSeries]</code> to predict all series at once and include option of adding residuals. This improves performance when predicting multiple series.

+ Refactor `predict_bootstrapping` in all Forecasters. The bootstrapping process has been optimized to improve performance. This may result in slightly different results when using the same seed as in previous versions.

+ Change the default value of `encoding` to `ordinal` in <code>[ForecasterRecursiveMultiSeries]</code>. This will avoid conflicts if the estimator does not support categorical variables by default.

+ Removed argument `engine` from <code>[bayesian_search_forecaster]</code> and <code>[bayesian_search_forecaster_multiseries]</code>.

+ The `pmdarima.ARIMA` estimator is no longer supported by the <code>[ForecasterSarimax]</code>. You can use the skforecast <code>[Sarimax]</code> model or, to continue using it, use skforecast 0.13.0 or lower.

+ `initialize_lags` in <code>[utils]</code> now returns the maximum lag, `max_lag`.

+ Removed attribute `window_size_diff` from all Forecasters. The window size extended by the order of differentiation is now calculated on `window_size`.

+ `lags` can be `None` when initializing any Forecaster that includes window features.

+ <code>[model_selection]</code> module has been divided internally into different modules to improve code organization (`_validation`, `_search`, `_split`).

+ Functions from `model_selection_multiseries` and `model_selection_sarimax` modules have been moved to the <code>[model_selection]</code> module.

+ <code>[model_selection]</code> functions now have a new argument `cv`. This argument expect an object of type <code>[TimeSeriesFold]</code> or <code>[OneStepAheadFold]</code> which allows to define the validation strategy using the arguments `initial_train_size`, `steps`, `gap`, `refit`, `fixed_train_size`, `skip_folds` and `allow_incomplete_folds`.

+ Added <code>[feature_selection]</code> module. The functions <code>[select_features]</code> and <code>[select_features_multiseries]</code> have been moved to this module.

+ The functions <code>[select_features]</code> and <code>[select_features_multiseries]</code> now have 3 returns: `selected_lags`, `selected_window_features` and `selected_exog`.

+ Refactor the `set_out_sample_residuals` method in all forecasters, it now expects `y_true` and `y_pred` as arguments instead of `residuals`.

+ `exog_to_direct` and `exog_to_direct_numpy` in <code>[utils]</code> now returns a the names of the columns of the transformed exogenous variables.

+ Renamed attributes in all Forecasters:

    + `encoding_mapping` has been renamed to `encoding_mapping_`.

    + `last_window` has been renamed to `last_window_`.

    + `index_type` has been renamed to `index_type_`.

    + `index_freq` has been renamed to `index_freq_`.

    + `training_range` has been renamed to `training_range_`.

    + `series_col_names` has been renamed to `series_names_in_`.

    + `included_exog` has been renamed to `exog_in_`.

    + `exog_type` has been renamed to `exog_type_in_`.

    + `exog_dtypes` has been renamed to `exog_dtypes_in_`.

    + `exog_col_names` has been renamed to `exog_names_in_`.

    + `series_X_train` has been renamed to `X_train_series_names_in_`.

    + `X_train_col_names` has been renamed to `X_train_features_names_out_`.

    + `binner_intervals` has been renamed to `binner_intervals_`.

    + `in_sample_residuals` has been renamed to `in_sample_residuals_`.

    + `out_sample_residuals` has been renamed to `out_sample_residuals_`.

    + `fitted` has been renamed to `is_fitted`.

+ Renamed arguments in different functions and methods:

    + `in_sample_residuals` has been renamed to `use_in_sample_residuals`.

    + `binned_residuals` has been renamed to `use_binned_residuals`.

    + `series_col_names` has been renamed to `series_names_in_` in the `check_predict_input`, `check_preprocess_exog_multiseries` and `initialize_transformer_series` functions in the <code>[utils]</code> module.

    + `series_X_train` has been renamed to `X_train_series_names_in_` in the `prepare_levels_multiseries` function in the <code>[utils]</code> module.

    + `exog_col_names` has been renamed to `exog_names_in_` in the `check_predict_input` and `check_preprocess_exog_multiseries` functions in the <code>[utils]</code> module.

    + `index_type` has been renamed to `index_type_` in the `check_predict_input` function in the <code>[utils]</code> module.

    + `index_freq` has been renamed to `index_freq_` in the `check_predict_input` function in the <code>[utils]</code> module.

    + `included_exog` has been renamed to `exog_in_` in the `check_predict_input` function in the <code>[utils]</code> module.

    + `exog_type` has been renamed to `exog_type_in_` in the `check_predict_input` function in the <code>[utils]</code> module.

    + `exog_dtypes` has been renamed to `exog_dtypes_in_` in the `check_predict_input` function in the <code>[utils]</code> module.

    + `fitted` has been renamed to `is_fitted` in the `check_predict_input` function in the <code>[utils]</code> module.

    + `use_in_sample` has been renamed to `use_in_sample_residuals` in the `prepare_residuals_multiseries` function in the <code>[utils]</code> module.

    + `in_sample_residuals` has been renamed to `use_in_sample_residuals` in the <code>[backtesting_forecaster]</code>, <code>[backtesting_forecaster_multiseries]</code> and `check_backtesting_input` (<code>[utils]</code> module) functions.

   + `binned_residuals` has been renamed to `use_binned_residuals` in the <code>[backtesting_forecaster]</code> function.

    + `in_sample_residuals` has been renamed to `in_sample_residuals_` in the `prepare_residuals_multiseries` function in the <code>[utils]</code> module.

    + `out_sample_residuals` has been renamed to `out_sample_residuals_` in the `prepare_residuals_multiseries` function in the <code>[utils]</code> module.

    + `last_window` has been renamed to `last_window_` in the `preprocess_levels_self_last_window_multiseries` function in the <code>[utils]</code> module.


**Fixed**

+ Fixed a bug where the `create_predict_X` method in recursive Forecasters did not correctly generate the matrix correctly when using transformations and/or differentiations.


## 0.13.0 <small>Aug 01, 2024</small> { id="0.13.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> Global Forecasters <code>[ForecasterAutoregMultiSeries]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code> are able to [predict series not seen during training](../user_guides/independent-multi-time-series-forecasting.ipynb#forecasting-unknown-series). This is useful when the user wants to predict a new series that was not included in the training data.

+ <span class="badge text-bg-feature">Feature</span> `encoding` can be set to `None` in Global Forecasters <code>[ForecasterAutoregMultiSeries]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code>. This option does [not add the encoded series ids](../user_guides/independent-multi-time-series-forecasting.ipynb#series-encoding-in-multi-series) to the estimator training matrix.

+ <span class="badge text-bg-feature">Feature</span> New `create_predict_X` method in all recursive and direct Forecasters to allow the user to inspect the matrix passed to the predict method of the estimator.

+ <span class="badge text-bg-feature">Feature</span> New module <code>[metrics]</code> with functions to calculate metrics for time series forecasting such as <code>[mean_absolute_scaled_error]</code> and <code>[root_mean_squared_scaled_error]</code>. Visit [Time Series Forecasting Metrics](../user_guides/metrics.ipynb) for more information.

+ <span class="badge text-bg-feature">Feature</span> New argument `add_aggregated_metric` in <code>[backtesting_forecaster_multiseries]</code> to include, in addition to the metrics for each level, the aggregated metric of all levels using the average (arithmetic mean), weighted average (weighted by the number of predicted values of each level) or pooling (the values of all levels are pooled and then the metric is calculated).

+ <span class="badge text-bg-feature">Feature</span> New argument `skip_folds` in <code>[model_selection]</code> and <code>[model_selection_multiseries]</code> functions. It allows the user to [skip some folds during backtesting](../user_guides/backtesting.ipynb#backtesting-with-skip-folds), which can be useful to speed up the backtesting process and thus the hyperparameter search.

+ <span class="badge text-bg-api-change">API Change</span> backtesting procedures now pass the training series to the metric functions so it can be used to calculate metrics that depend on the training series.

+ <span class="badge text-bg-api-change">API Change</span> Changed the default value of the `transformer_series` argument to `None` in the Global Forecasters <code>[ForecasterAutoregMultiSeries]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code>. In most cases, tree-based models are used as estimators in these forecasters, so no transformation is applied by default as it is not necessary.

**Added**

+ Support for `Python 3.12`.

+ `keras` has been added as an optional dependency, tag `deeplearning`, to use the <code>[ForecasterRnn]</code>.

+ `PyTorch` backend for the <code>[ForecasterRnn]</code>.

+ New `create_predict_X` method in all recursive and direct Forecasters to allow the user to inspect the matrix passed to the predict method of the estimator.

+ New `_create_predict_inputs` method in all Forecasters to unify the inputs of the predict methods.

+ New plot function <code>[plot_prediction_intervals]</code> in the <code>[plot]</code> module to plot predicted intervals.

+ New module <code>[metrics]</code> with functions to calculate metrics for time series forecasting such as `mean_absolute_scaled_error` and `root_mean_squared_scaled_error`.

+ New argument `skip_folds` in <code>[model_selection]</code> and <code>[model_selection_multiseries]</code> functions. It allows the user to skip some folds during backtesting, which can be useful to speed up the backtesting process and thus the hyperparameter search.

+ New function <code>[plot_prediction_intervals]</code> in module <code>[plot]</code>.

+ Global Forecasters <code>[ForecasterAutoregMultiSeries]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code> are able to predict series not seen during training. This is useful when the user wants to predict a new series that was not included in the training data.

+ `encoding` can be set to `None` in Global Forecasters <code>[ForecasterAutoregMultiSeries]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code>. This option does not add the encoded series ids to the estimator training matrix.

+ New argument `add_aggregated_metric` in <code>[backtesting_forecaster_multiseries]</code> to include, in addition to the metrics for each level, the aggregated metric of all levels using the average (arithmetic mean), weighted average (weighted by the number of predicted values of each level) or pooling (the values of all levels are pooled and then the metric is calculated).

+ New argument `aggregate_metric` in <code>[grid_search_forecaster_multiseries]</code>, <code>[random_search_forecaster_multiseries]</code> and <code>[bayesian_search_forecaster_multiseries]</code> to select the aggregation method used to combine the metric(s) of all levels during the hyperparameter search. The available methods are: mean (arithmetic mean), weighted (weighted by the number of predicted values of each level) and pool (the values of all levels are pooled and then the metric is calculated). If more than one metric and/or aggregation method is used, all are reported in the results, but the first of each is used to select the best model.

+ New class <code>DateTimeFeatureTransformer</code> and function <code>create_datetime_features</code> in the <code>[preprocessing]</code> module to create datetime and calendar features from a datetime index.

**Changed**

+ Deprecated `python 3.8` compatibility.

+ Update [project dependencies](../quick-start/how-to-install.md).

+ Change default value of `n_bins` when initializing <code>[ForecasterAutoreg]</code> from 15 to 10.

+ Refactor `_recursive_predict` in all recursive forecasters.

+ Change default value of `transformer_series` when initializing <code>[ForecasterAutoregMultiSeries]</code> and <code>[ForecasterAutoregMultiSeriesCustom]</code> from `StandardScaler()` to `None`.

+ Function `_get_metric` moved from <code>[model_selection]</code> to <code>[metrics]</code>.

+ Change information message when `verbose` is `True` in <code>[backtesting_forecaster]</code> and <code>[backtesting_forecaster_multiseries]</code>.

+ `select_n_jobs_backtesting` and `select_n_jobs_fit` in <code>[utils]</code> return `n_jobs = 1` if estimator is `LGBMRegressor`. This is because `lightgbm` is highly optimized for gradient boosting and parallelizes operations at a very fine-grained level, making additional parallelization unnecessary and potentially harmful due to resource contention.

+ `metric_values` returned by <code>[backtesting_forecaster]</code> and <code>[backtesting_sarimax]</code> is a `pandas DataFrame` with one column per metric instead of a `list`.

**Fixed**

+ Bug fix in <code>[backtesting_forecaster_multiseries]</code> using a <code>[ForecasterAutoregMultiSeries]</code> or <code>[ForecasterAutoregMultiSeriesCustom]</code> that includes differentiation.


## 0.12.1 <small>May 20, 2024</small> { id="0.12.1" }

<span class="badge text-bg-fix">Fix</span> This is a minor release to fix a bug.

**Added**


**Changed**


**Fixed**

+ Bug fix when storing `last_window` using a [`ForecasterAutoregMultiSeries`] that includes differentiation.


## 0.12.0 <small>May 05, 2024</small> { id="0.12.0" }

The main changes in this release are:

+ <span class="badge text-bg-feature">Feature</span> Multiseries forecaster (Global Models) can be trained using [series of different lengths and with different exogenous variables](https://skforecast.org/latest/user_guides/multi-series-with-different-length-and-different_exog) per series.

+ <span class="badge text-bg-feature">Feature</span> New functionality to [select features](https://skforecast.org/latest/user_guides/feature-selection) using scikit-learn selectors ([`select_features`](https://skforecast.org/latest/api/model_selection#skforecast.model_selection.model_selection.select_features) and [`select_features_multiseries`](https://skforecast.org/0.12.0/api/model_selection_multiseries#skforecast.model_selection_multiseries.model_selection_multiseries.select_features_multiseries)).

+ <span class="badge text-bg-feature">Feature</span> Added new forecaster [`ForecasterRnn`](https://skforecast.org/latest/api/forecasterrnn) to create forecasting models based on [deep learning](https://skforecast.org/latest/user_guides/forecasting-with-deep-learning-rnn-lstm) (RNN and LSTM).

+ <span class="badge text-bg-feature">Feature</span> New method to [predict intervals conditioned on the range of the predicted values](https://skforecast.org/0.12.0/user_guides/probabilistic-forecasting#intervals-conditioned-on-predicted-values-binned-residuals). This is can help to improve the interval coverage when the residuals are not homoscedastic ([`ForecasterAutoreg`](https://skforecast.org/0.12.0/api/forecasterautoreg)).

+ <span class="badge text-bg-enhancement">Enhancement</span> [Bayesian hyperparameter search](https://skforecast.org/latest/user_guides/independent-multi-time-series-forecasting#hyperparameter-tuning-and-lags-selection-multi-series) is now available for all multiseries forecasters using `optuna` as the search engine.

+ <span class="badge text-bg-enhancement">Enhancement</span> All Recursive Forecasters are now able to [differentiate the time series](https://skforecast.org/latest/user_guides/time-series-differentiation) before modeling it.

+ <span class="badge text-bg-api-change">API Change</span> Changed the default value of the `transformer_series` argument to use a `StandardScaler()` in the Global Forecasters ([`ForecasterAutoregMultiSeries`](https://skforecast.org/0.12.0/api/forecastermultiseries), [`ForecasterAutoregMultiSeriesCustom`](https://skforecast.org/0.12.0/api/forecastermultiseriescustom) and [`ForecasterAutoregMultiVariate`](https://skforecast.org/0.12.0/api/forecastermultivariate)).

**Added**

+ Added `bayesian_search_forecaster_multiseries` function to `model_selection_multiseries` module. This function performs a Bayesian hyperparameter search for the `ForecasterAutoregMultiSeries`, `ForecasterAutoregMultiSeriesCustom`, and `ForecasterAutoregMultiVariate` using `optuna` as the search engine.

+ `ForecasterAutoregMultiVariate` allows to include None when lags is a dict so that a series does not participate in the construction of X_train.

+ The `output_file` argument has been added to the hyperparameter search functions in the `model_selection`, `model_selection_multiseries` and `model_selection_sarimax` modules to save the results of the hyperparameter search in a tab-separated values (TSV) file.

+ New argument `binned_residuals` in method `predict_interval` allows to condition the bootstrapped residuals on range of the predicted values. 

+ Added `save_custom_functions` argument to the `save_forecaster` function in the `utils` module. If `True`, save custom functions used in the forecaster (`fun_predictors` and `weight_func`) as .py files. Custom functions must be available in the environment where the forecaster is loaded.

+ Added `select_features` and `select_features_multiseries` functions to the `model_selection` and `model_selection_multiseries` modules to perform feature selection using scikit-learn selectors.

+ Added `sort_importance` argument to `get_feature_importances` method in all Forecasters. If `True`, sort the feature importances in descending order.

+ Added `initialize_lags_grid` function to `model_selection` module. This function initializes the lags to be used in the hyperparameter search functions in `model_selection` and `model_selection_multiseries`.

+ Added `_initialize_levels_model_selection_multiseries` function to `model_selection_multiseries` module. This function initializes the levels of the series to be used in the model selection functions.

+ Added `set_dark_theme` function to the `plot` module to set a dark theme for matplotlib plots.

+ Allow tuple type for `lags` argument in all Forecasters.

+ Argument `differentiation` in all Forecasters to model the n-order differentiated time series.

+ Added `window_size_diff` attribute to all Forecasters. It stores the size of the window (`window_size`) extended by the order of differentiation. Added  to all Forecasters for API consistency.

+ Added `store_last_window` parameter to `fit` method in Forecasters. If `True`, store the last window of the training data.

+ Added `utils.set_skforecast_warnings` function to set the warnings of the skforecast package.

+ Added new forecaster `ForecasterRnn` to create forecasting models based on deep learning (RNN and LSTM).

+ Added new function `create_and_compile_model` to module `skforecast.ForecasterRnn.utils` to help to create and compile a RNN or LSTM models to be used in `ForecasterRnn`.

**Changed**

+ Deprecated argument `lags_grid` in `bayesian_search_forecaster`. Use `search_space` to define the candidate values for the lags. This allows the lags to be optimized along with the other hyperparameters of the estimator in the bayesian search.

+ `n_boot` argument in `predict_interval`changed from 500 to 250.

+ Changed the default value of the `transformer_series` argument to use a `StandardScaler()` in the Global Forecasters (`ForecasterAutoregMultiSeries`, `ForecasterAutoregMultiSeriesCustom` and `ForecasterAutoregMultiVariate`).

+ Refactor `utils.select_n_jobs_backtesting` to use the forecaster directly instead of `forecaster_name` and `estimator_name`.

+ Remove `_backtesting_forecaster_verbose` in model_selection in favor of `_create_backtesting_folds`, (deprecated since 0.8.0).

**Fixed**

+ Small bug in `utils.select_n_jobs_backtesting`, rename `ForecasterAutoregMultiseries` to `ForecasterAutoregMultiSeries`.


## 0.11.0 <small>Nov 16, 2023</small> { id="0.11.0" }

The main changes in this release are:

+ New `predict_quantiles` method in all Autoreg Forecasters to calculate the specified quantiles for each step.

+ Create `ForecasterBaseline.ForecasterEquivalentDate`, a Forecaster to create simple model that serves as a basic reference for evaluating the performance of more complex models.

**Added**

+ Added `skforecast.datasets` module. It contains functions to load data for our examples and user guides.

+ Added `predict_quantiles` method to all Autoreg Forecasters.

+ Added `SkforecastVersionWarning` to the `exception` module. This warning notify that the skforecast version installed in the environment differs from the version used to initialize the forecaster when using `load_forecaster`.

+ Create `ForecasterBaseline.ForecasterEquivalentDate`, a Forecaster to create simple model that serves as a basic reference for evaluating the performance of more complex models.

**Changed**

+ Enhance the management of internal copying in skforecast to minimize the number of copies, thereby accelerating data processing.

**Fixed**

+ Rename `self.skforecast_version` attribute to `self.skforecast_version` in all Forecasters.

+ Fixed a bug where the `create_train_X_y` method did not correctly align lags and exogenous variables when the index was not a Pandas index in all Forecasters.


## 0.10.1 <small>Sep 26, 2023</small> { id="0.10.1" }

This is a minor release to fix a bug when using `grid_search_forecaster`, `random_search_forecaster` or `bayesian_search_forecaster` with a Forecaster that includes differentiation.

**Added**


**Changed**


**Fixed**

+ Bug fix `grid_search_forecaster`, `random_search_forecaster` or `bayesian_search_forecaster` with a Forecaster that includes differentiation.


## 0.10.0 <small>Sep 07, 2023</small> { id="0.10.0" }

The main changes in this release are:

+ New `Sarimax.Sarimax` model. A wrapper of `statsmodels.SARIMAX` that follows the scikit-learn API and can be used with the `ForecasterSarimax`.

+ Added `differentiation` argument to `ForecasterAutoreg` and `ForecasterAutoregCustom` to model the n-order differentiated time series using the new skforecast preprocessor `TimeSeriesDifferentiator`.

**Added**

+ New `Sarimax.Sarimax` model. A wrapper of `statsmodels.SARIMAX` that follows the scikit-learn API.

+ Added `skforecast.preprocessing.TimeSeriesDifferentiator` to preprocess time series by differentiating or integrating them (reverse differentiation).

+ Added `differentiation` argument to `ForecasterAutoreg` and `ForecasterAutoregCustom` to model the n-order differentiated time series.

**Changed**

+ Refactor `ForecasterSarimax` to work with both skforecast Sarimax and pmdarima ARIMA models.

+ Replace `setup.py` with `pyproject.toml`.

**Fixed**


## 0.9.1 <small>Jul 14, 2023</small> { id="0.9.1" }

The main changes in this release are:

+ Fix imports in `skforecast.utils` module to correctly import `sklearn.linear_model` into the `select_n_jobs_backtesting` and `select_n_jobs_fit_forecaster` functions.

**Added**

**Changed**

**Fixed**

+ Fix imports in `skforecast.utils` module to correctly import `sklearn.linear_model` into the `select_n_jobs_backtesting` and `select_n_jobs_fit_forecaster` functions.


## 0.9.0 <small>Jul 09, 2023</small> { id="0.9.0" }

The main changes in this release are:

+ `ForecasterAutoregDirect` and `ForecasterAutoregMultiVariate` include the `n_jobs` argument in their `fit` method, allowing multi-process parallelization for improved performance.

+ All backtesting and grid search functions have been extended to include the `n_jobs` argument, allowing multi-process parallelization for improved performance.

+ Argument `refit` now can be also an `integer` in all backtesting dependent functions in modules `model_selection`, `model_selection_multiseries`, and `model_selection_sarimax`. This allows the Forecaster to be trained every this number of iterations.

+ `ForecasterAutoregMultiSeries` and `ForecasterAutoregMultiSeriesCustom` can be trained using series of different lengths. This means that the model can handle datasets with different numbers of data points in each series.

**Added**

+ Support for `scikit-learn 1.3.x`.

+ Argument `n_jobs='auto'` to `fit` method in `ForecasterAutoregDirect` and `ForecasterAutoregMultiVariate` to allow multi-process parallelization.

+ Argument `n_jobs='auto'` to all backtesting dependent functions in modules `model_selection`, `model_selection_multiseries` and `model_selection_sarimax` to allow multi-process parallelization.

+ Argument `refit` now can be also an `integer` in all backtesting dependent functions in modules `model_selection`, `model_selection_multiseries`, and `model_selection_sarimax`. This allows the Forecaster to be trained every this number of iterations.

+ `ForecasterAutoregMultiSeries` and `ForecasterAutoregMultiSeriesCustom` allow to use series of different lengths for training.

+ Added `show_progress` to grid search functions.

+ Added functions `select_n_jobs_backtesting` and `select_n_jobs_fit_forecaster` to `utils` to select the number of jobs to use during multi-process parallelization.

**Changed**

+ Remove `get_feature_importance` in favor of `get_feature_importances` in all Forecasters, (deprecated since 0.8.0).

+ The `model_selection._create_backtesting_folds` function now also returns the last window indices and whether or not to train the forecaster.

+ The `model_selection` functions `_backtesting_forecaster_refit` and `_backtesting_forecaster_no_refit` have been unified in `_backtesting_forecaster`.

+ The `model_selection_multiseries` functions `_backtesting_forecaster_multiseries_refit` and `_backtesting_forecaster_multiseries_no_refit` have been unified in `_backtesting_forecaster_multiseries`.

+ The `model_selection_sarimax` functions `_backtesting_refit_sarimax` and `_backtesting_no_refit_sarimax` have been unified in `_backtesting_sarimax`.

+ `utils.preprocess_y` allows a pandas DataFrame as input.

**Fixed**

+ Ensure reproducibility of Direct Forecasters when using `predict_bootstrapping`, `predict_dist` and `predict_interval` with a `list` of steps.

+ The `create_train_X_y` method returns a dict of pandas Series as `y_train` in `ForecasterAutoregDirect` and `ForecasterAutoregMultiVariate`. This ensures that each series has the appropriate index according to the step to be trained.

+ The `filter_train_X_y_for_step` method in `ForecasterAutoregDirect` and `ForecasterAutoregMultiVariate` now updates the index of `X_train_step` to ensure correct alignment with `y_train_step`.


## 0.8.1 <small>May 27, 2023</small> { id="0.8.1" }

**Added**

- Argument `store_in_sample_residuals=True` in `fit` method added to all forecasters to speed up functions such as backtesting.

**Changed**

- Refactor `utils.exog_to_direct` and `utils.exog_to_direct_numpy` to increase performance.

**Fixed**

- `utils.check_exog_dtypes` now compares the `dtype.name` instead of the `dtype`. (suggested by Metaming https://github.com/Metaming)


## 0.8.0 <small>May 16, 2023</small> { id="0.8.0" }

**Added**

+ Added the `fit_kwargs` argument to all forecasters to allow the inclusion of additional keyword arguments passed to the estimator's `fit` method.

+ Added the `set_fit_kwargs` method to set the `fit_kwargs` attribute.
  
+ Support for `pandas 2.0.x`.

+ Added `exceptions` module with custom warnings.

+ Added function `utils.check_exog_dtypes` to issue a warning if exogenous variables are one of type `init`, `float`, or `category`. Raise Exception if `exog` has categorical columns with non integer values.

+ Added function `utils.get_exog_dtypes` to get the data types of the exogenous variables included during the training of the forecaster model. 

+ Added function `utils.cast_exog_dtypes` to cast data types of the exogenous variables using a dictionary as a mapping.

+ Added function `utils.check_select_fit_kwargs` to check if the argument `fit_kwargs` is a dictionary and select only the keys used by the `fit` method of the estimator.

+ Added function `model_selection._create_backtesting_folds` to provide train/test indices (position) for backtesting functions.

+ Added argument `gap` to functions in `model_selection`, `model_selection_multiseries` and `model_selection_sarimax` to omit observations between training and prediction.

+ Added argument `show_progress` to functions `model_selection.backtesting_forecaster`, `model_selection_multiseries.backtesting_forecaster_multiseries` and `model_selection_sarimax.backtesting_forecaster_sarimax` to indicate weather to show a progress bar.

+ Added argument `remove_suffix`, default `False`, to the method `filter_train_X_y_for_step()` in `ForecasterAutoregDirect` and `ForecasterAutoregMultiVariate`. If `remove_suffix=True` the suffix "_step_i" will be removed from the column names of the training matrices.

**Changed**

+ Rename optional dependency package `statsmodels` to `sarimax`. Now only `pmdarima` will be installed, `statsmodels` is no longer needed.

+ Rename `get_feature_importance()` to `get_feature_importances()` in all Forecasters. `get_feature_importance()` method will me removed in skforecast 0.9.0.

+ Refactor `get_feature_importances()` in all Forecasters.

+ Remove `model_selection_statsmodels` in favor of `ForecasterSarimax` and `model_selection_sarimax`, (deprecated since 0.7.0).

+ Remove attributes `create_predictors` and `source_code_create_predictors` in favor of `fun_predictors` and `source_code_fun_predictors` in `ForecasterAutoregCustom`, (deprecated since 0.7.0).

+ The `utils.check_exog` function now includes a new optional parameter, `allow_nan`, that controls whether a warning should be issued if the input `exog` contains NaN values. 

+ `utils.check_exog` is applied before and after `exog` transformations.

+ The `utils.preprocess_y` function now includes a new optional parameter, `return_values`, that controls whether to return a numpy ndarray with the values of y or not. This new option is intended to avoid copying data when it is not necessary.

+ The `utils.preprocess_exog` function now includes a new optional parameter, `return_values`, that controls whether to return a numpy ndarray with the values of y or not. This new option is intended to avoid copying data when it is not necessary.

+ Replaced `tqdm.tqdm` by `tqdm.auto.tqdm`.

+ Refactor `utils.exog_to_direct`.

**Fixed**

+ The dtypes of exogenous variables are maintained when generating the training matrices with the `create_train_X_y` method in all the Forecasters.


## 0.7.0 <small>Mar 21, 2023</small> { id="0.7.0" }

**Added**

+ Class `ForecasterAutoregMultiSeriesCustom`.

+ Class `ForecasterSarimax` and `model_selection_sarimax` (wrapper of [pmdarima](http://alkaline-ml.com/pmdarima/modules/generated/pmdarima.arima.ARIMA.html#pmdarima.arima.ARIMA)).
  
+ Method `predict_interval()` to `ForecasterAutoregDirect` and `ForecasterAutoregMultiVariate`.

+ Method `predict_bootstrapping()` to all forecasters, generate multiple forecasting predictions using a bootstrapping process.

+ Method `predict_dist()` to all forecasters, fit a given probability distribution for each step using a bootstrapping process.

+ Function `plot_prediction_distribution` in module `plot`.

+ Alias `backtesting_forecaster_multivariate` for `backtesting_forecaster_multiseries` in `model_selection_multiseries` module.

+ Alias `grid_search_forecaster_multivariate` for `grid_search_forecaster_multiseries` in `model_selection_multiseries` module.

+ Alias `random_search_forecaster_multivariate` for `random_search_forecaster_multiseries` in `model_selection_multiseries` module.

+ Attribute `forecaster_id` to all Forecasters.

**Changed**

+ Deprecated `python 3.7` compatibility.

+ Added `python 3.11` compatibility.

+ `model_selection_statsmodels` is deprecated in favor of `ForecasterSarimax` and `model_selection_sarimax`. It will be removed in version 0.8.0.

+ Remove `levels_weights` argument in `grid_search_forecaster_multiseries` and `random_search_forecaster_multiseries`, deprecated since version 0.6.0. Use `series_weights` and `weights_func` when creating the forecaster instead.

+ Attributes `create_predictors` and `source_code_create_predictors` renamed to `fun_predictors` and `source_code_fun_predictors` in `ForecasterAutoregCustom`. Old names will be removed in version 0.8.0.

+ Remove engine `'skopt'` in `bayesian_search_forecaster` in favor of engine `'optuna'`. To continue using it, use skforecast 0.6.0.

+ `in_sample_residuals` and `out_sample_residuals` are stored as numpy ndarrays instead of pandas series.

+ In `ForecasterAutoregMultiSeries`, `set_out_sample_residuals()` is now expecting a `dict` for the `residuals` argument instead of a `pandas DataFrame`.

+ Remove the `scikit-optimize` dependency.

**Fixed**

+ Remove operator `**` in `set_params()` method for all forecasters.

+ Replace `getfullargspec` in favor of `inspect.signature` (contribution by @jordisilv).


## 0.6.0 <small>Nov 30, 2022</small> { id="0.6.0" }

**Added**

+ Class `ForecasterAutoregMultivariate`.

+ Function `initialize_lags` in `utils` module  to create lags values in the initialization of forecasters (applies to all forecasters).

+ Function `initialize_weights` in `utils` module to check and initialize arguments `series_weights`and `weight_func` (applies to all forecasters).

+ Argument `weights_func` in all Forecasters to allow weighted time series forecasting. Individual time based weights can be assigned to each value of the series during the model training.

+ Argument `series_weights` in `ForecasterAutoregMultiSeries` to define individual weights each series.

+ Include argument `random_state` in all Forecasters `set_out_sample_residuals` methods for random sampling with reproducible output.

+ In `ForecasterAutoregMultiSeries`, `predict` and `predict_interval` methods allow the simultaneous prediction of multiple levels.

+ `backtesting_forecaster_multiseries` allows backtesting multiple levels simultaneously.

+ `metric` argument can be a list in `grid_search_forecaster_multiseries`, `random_search_forecaster_multiseries`. If `metric` is a `list`, multiple metrics will be calculated. (suggested by Pablo Dávila Herrero https://github.com/Pablo-Davila)

+ Function `multivariate_time_series_corr` in module `utils`.

+ Function `plot_multivariate_time_series_corr` in module `plot`.
  
**Changed**

+ `ForecasterAutoregDirect` allows to predict specific steps.

+ Remove `ForecasterAutoregMultiOutput` in favor of `ForecasterAutoregDirect`, (deprecated since 0.5.0).

+ Rename function `exog_to_multi_output` to `exog_to_direct` in `utils` module.

+ In `ForecasterAutoregMultiSeries`, rename parameter `series_levels` to `series_col_names`.

+ In `ForecasterAutoregMultiSeries` change type of `out_sample_residuals` to a `dict` of numpy ndarrays.

+ In `ForecasterAutoregMultiSeries`, delete argument `level` from method `set_out_sample_residuals`.

+ In `ForecasterAutoregMultiSeries`, `level` argument of `predict` and `predict_interval` renamed to `levels`.

+ In `backtesting_forecaster_multiseries`, `level` argument of `predict` and `predict_interval` renamed to `levels`.

+ In `check_predict_input` function, argument `level` renamed to `levels` and `series_levels` renamed to `series_col_names`.

+ In `backtesting_forecaster_multiseries`, `metrics_levels` output is now a pandas DataFrame.

+ In `grid_search_forecaster_multiseries` and `random_search_forecaster_multiseries`, argument `levels_weights` is deprecated since version 0.6.0, and will be removed in version 0.7.0. Use `series_weights` and `weights_func` when creating the forecaster instead.

+ Refactor `_create_lags_` in `ForecasterAutoreg`, `ForecasterAutoregDirect` and `ForecasterAutoregMultiSeries`. (suggested by Bennett https://github.com/Bennett561)

+ Refactor `backtesting_forecaster` and `backtesting_forecaster_multiseries`.

+ In `ForecasterAutoregDirect`, `filter_train_X_y_for_step` now starts at 1 (before 0).

+ In `ForecasterAutoregDirect`, DataFrame `y_train` now start with 1, `y_step_1` (before `y_step_0`).

+ Remove `cv_forecaster` from module `model_selection`.

**Fixed**

+ In `ForecasterAutoregMultiSeries`, argument `last_window` predict method now works when it is a pandas DataFrame.

+ In `ForecasterAutoregMultiSeries`, fix bug transformers initialization.


## 0.5.1 <small>Oct 05, 2022</small> { id="0.5.1" }

**Added**

+ Check that `exog` and `y` have the same length in `_evaluate_grid_hyperparameters` and `bayesian_search_forecaster` to avoid fit exception when `return_best`.

+ Check that `exog` and `series` have the same length in `_evaluate_grid_hyperparameters_multiseries` to avoid fit exception when `return_best`.

**Changed**

+ Argument `levels_list` in `grid_search_forecaster_multiseries`, `random_search_forecaster_multiseries` and `_evaluate_grid_hyperparameters_multiseries` renamed to `levels`.

**Fixed**

+ `ForecasterAutoregMultiOutput` updated to match `ForecasterAutoregDirect`.

+ Fix Exception to raise when `level_weights` does not add up to a number close to 1.0 (before was exactly 1.0) in `grid_search_forecaster_multiseries`, `random_search_forecaster_multiseries` and `_evaluate_grid_hyperparameters_multiseries`.

+ `Create_train_X_y` in `ForecasterAutoregMultiSeries` now works when the forecaster is not fitted.


## 0.5.0 <small>Sep 23, 2022</small> { id="0.5.0" }

**Added**

+ New arguments `transformer_y` (`transformer_series` for multiseries) and `transformer_exog` in all forecaster classes. It is for transforming (scaling, max-min, ...) the modeled time series and exogenous variables inside the forecaster.

+ Functions in utils `transform_series` and `transform_dataframe` to carry out the transformation of the modeled time series and exogenous variables.

+ Functions `_backtesting_forecaster_verbose`, `random_search_forecaster`, `_evaluate_grid_hyperparameters`, `bayesian_search_forecaster`, `_bayesian_search_optuna` and `_bayesian_search_skopt` in model_selection.

+ Created `ForecasterAutoregMultiSeries` class for modeling multiple time series simultaneously.

+ Created module `model_selection_multiseries`. Functions: `_backtesting_forecaster_multiseries_refit`, `_backtesting_forecaster_multiseries_no_refit`, `backtesting_forecaster_multiseries`, `grid_search_forecaster_multiseries`, `random_search_forecaster_multiseries` and `_evaluate_grid_hyperparameters_multiseries`.

+ Function `_check_interval` in utils. (suggested by Thomas Karaouzene https://github.com/tkaraouzene)

+ `metric` can be a list in `backtesting_forecaster`, `grid_search_forecaster`, `random_search_forecaster`, `backtesting_forecaster_multiseries`. If `metric` is a `list`, multiple metrics will be calculated. (suggested by Pablo Dávila Herrero https://github.com/Pablo-Davila)

+ Skforecast works with python 3.10.

+ Functions `save_forecaster` and `load_forecaster` to module utils.

+ `get_feature_importance()` method checks if the forecast is fitted.

**Changed**

+ `backtesting_forecaster` change default value of argument `fixed_train_size: bool=True`.

+ Remove argument `set_out_sample_residuals` in function `backtesting_forecaster` (deprecated since 0.4.2).

+ `backtesting_forecaster` verbose now includes fold size.

+ `grid_search_forecaster` results include the name of the used metric as column name.

+ Remove `get_coef` method from `ForecasterAutoreg`, `ForecasterAutoregCustom` and `ForecasterAutoregMultiOutput` (deprecated since 0.4.3).

+ `_get_metric` now allows `mean_squared_log_error`.

+ `ForecasterAutoregMultiOutput` has been renamed to `ForecasterAutoregDirect`. `ForecasterAutoregMultiOutput` will be removed in version 0.6.0.

+ `check_predict_input` updated to check `ForecasterAutoregMultiSeries` inputs.

+ `set_out_sample_residuals` has a new argument `transform` to transform the residuals before being stored.

**Fixed**

+ `fit` now stores `last_window` values with len = forecaster.max_lag in ForecasterAutoreg and ForecasterAutoregCustom.

+ `in_sample_residuals` stored as a `pd.Series` when `len(residuals) > 1000`.


## 0.4.3 <small>Mar 18, 2022</small> { id="0.4.3" }

**Added**

+ Checks if all elements in lags are `int` when creating ForecasterAutoreg and ForecasterAutoregMultiOutput.

+ Add `fixed_train_size: bool=False` argument to `backtesting_forecaster` and `backtesting_sarimax`

**Changed**

+ Rename `get_metric` to `_get_metric`.

+ Functions in model_selection module allow custom metrics.

+ Functions in model_selection_statsmodels module allow custom metrics.

+ Change function `set_out_sample_residuals` (ForecasterAutoreg and ForecasterAutoregCustom), `residuals` argument must be a `pandas Series` (was `numpy ndarray`).

+ Returned value of backtesting functions (model_selection and model_selection_statsmodels) is now a `float` (was `numpy ndarray`).

+ `get_coef` and `get_feature_importance` methods unified in `get_feature_importance`.

**Fixed**

+ Requirements versions.

+ Method `fit` doesn't remove `out_sample_residuals` each time the forecaster is fitted.

+ Added random seed to residuals downsampling (ForecasterAutoreg and ForecasterAutoregCustom)


## 0.4.2 <small>Jan 08, 2022</small> { id="0.4.2" }

**Added**

+ Increased verbosity of function `backtesting_forecaster()`.

+ Random state argument in `backtesting_forecaster()`.

**Changed**

+ Function `backtesting_forecaster()` do not modify the original forecaster.

+ Deprecated argument `set_out_sample_residuals` in function `backtesting_forecaster()`.

+ Function `model_selection.time_series_spliter` renamed to `model_selection.time_series_splitter`

**Fixed**

+ Methods `get_coef` and `get_feature_importance` of `ForecasterAutoregMultiOutput` class return proper feature names.


## 0.4.1 <small>Dec 13, 2021</small> { id="0.4.1" }

**Added**

**Changed**

**Fixed**

+ `fit` and `predict` transform pandas Series and DataFrames to numpy arrays if estimator is XGBoost.


## 0.4.0 <small>Dec 10, 2021</small> { id="0.4.0" }

Version 0.4 has undergone a huge code refactoring. Main changes are related to input-output formats (only pandas Series and DataFrames are allowed although internally numpy arrays are used for performance) and model validation methods (unified into backtesting with and without refit).

**Added**

+ `ForecasterBase` as parent class

**Changed**

+ Argument `y` must be pandas Series. Numpy ndarrays are not allowed anymore.

+ Argument `exog` must be pandas Series or pandas DataFrame. Numpy ndarrays are not allowed anymore.

+ Output of `predict` is a pandas Series with index according to the steps predicted.

+ Scikit-learn pipelines are allowed as estimators.

+ `backtesting_forecaster` and `backtesting_forecaster_intervals` have been combined in a single function.

    + It is possible to backtest forecasters already trained.
    + `ForecasterAutoregMultiOutput` allows incomplete folds.
    + It is possible to update `out_sample_residuals` with backtesting residuals.
    
+ `cv_forecaster` has the option to update `out_sample_residuals` with backtesting residuals.

+ `backtesting_sarimax_statsmodels` and `cv_sarimax_statsmodels` have been combined in a single function.

+ `gridsearch_forecaster` use backtesting as validation strategy with the option of refit.

+ Extended information when printing `Forecaster` object.

+ All static methods for checking and preprocessing inputs moved to module utils.

+ Remove deprecated class `ForecasterCustom`.

**Fixed**


## 0.3.0 <small>Sep 01, 2021</small> { id="0.3.0" }

**Added**

+ New module model_selection_statsmodels to cross-validate, backtesting and grid search AutoReg and SARIMAX models from statsmodels library:
    + `backtesting_autoreg_statsmodels`
    + `cv_autoreg_statsmodels`
    + `backtesting_sarimax_statsmodels`
    + `cv_sarimax_statsmodels`
    + `grid_search_sarimax_statsmodels`
    
+ Added attribute window_size to `ForecasterAutoreg` and `ForecasterAutoregCustom`. It is equal to `max_lag`.

**Changed**

+ `cv_forecaster` returns cross-validation metrics and cross-validation predictions.
+ Added an extra column for each parameter in the dataframe returned by `grid_search_forecaster`.
+ statsmodels 0.12.2 added to requirements

**Fixed**


## 0.2.0 <small>Aug 26, 2021</small> { id="0.2.0" }

**Added**


+ Multiple exogenous variables can be passed as pandas DataFrame.

+ Documentation at https://skforecast.org

+ New unit test

+ Increased typing

**Changed**

+ New implementation of `ForecasterAutoregMultiOutput`. The training process in the new version creates a different X_train for each step. See [Direct multi-step forecasting](https://github.com/skforecast/skforecast#introduction) for more details. Old version can be access with `skforecast.deprecated.ForecasterAutoregMultiOutput`.

**Fixed**


## 0.1.9 <small>Jul 27, 2021</small> { id="0.1.9" }

**Added**

+ Logging total number of models to fit in `grid_search_forecaster`.

+ Class `ForecasterAutoregCustom`.

+ Method `create_train_X_y` to facilitate access to the training data matrix created from `y` and `exog`.

**Changed**


+ New implementation of `ForecasterAutoregMultiOutput`. The training process in the new version creates a different X_train for each step. See [Direct multi-step forecasting](https://github.com/skforecast/skforecast#introduction) for more details. Old version can be accessed with `skforecast.deprecated.ForecasterAutoregMultiOutput`.

+ Class `ForecasterCustom` has been renamed to `ForecasterAutoregCustom`. However, `ForecasterCustom` will still remain to keep backward compatibility.

+ Argument `metric` in `cv_forecaster`, `backtesting_forecaster`, `grid_search_forecaster` and `backtesting_forecaster_intervals` changed from 'neg_mean_squared_error', 'neg_mean_absolute_error', 'neg_mean_absolute_percentage_error' to 'mean_squared_error', 'mean_absolute_error', 'mean_absolute_percentage_error'.

+ Check if argument `metric` in `cv_forecaster`, `backtesting_forecaster`, `grid_search_forecaster` and `backtesting_forecaster_intervals` is one of 'mean_squared_error', 'mean_absolute_error', 'mean_absolute_percentage_error'.

+ `time_series_spliter` doesn't include the remaining observations in the last complete fold but in a new one when `allow_incomplete_fold=True`. Take in consideration that incomplete folds with few observations could overestimate or underestimate the validation metric.

**Fixed**

+ Update lags of  `ForecasterAutoregMultiOutput` after `grid_search_forecaster`.


## 0.1.8.1 <small>May 17, 2021</small> { id="0.1.8.1" }

**Added**

+ `set_out_sample_residuals` method to store or update out of sample residuals used by `predict_interval`.

**Changed**

+ `backtesting_forecaster_intervals` and `backtesting_forecaster` print number of steps per fold.

+ Only stored up to 1000 residuals.

+ Improved verbose in `backtesting_forecaster_intervals`.

**Fixed**

+ Warning of incomplete folds when using `backtesting_forecast` with a  `ForecasterAutoregMultiOutput`.

+ `ForecasterAutoregMultiOutput.predict` allow exog data longer than needed (steps).

+ `backtesting_forecast` prints correctly the number of folds when remainder observations are cero.

+ Removed named argument X in `self.estimator.predict(X)` to allow using XGBoost estimator.

+ Values stored in `self.last_window` when training `ForecasterAutoregMultiOutput`. 


## 0.1.8 <small>Apr 02, 2021</small> { id="0.1.8" }

**Added**

- Class `ForecasterAutoregMultiOutput.py`: forecaster with direct multi-step predictions.
- Method `ForecasterCustom.predict_interval` and  `ForecasterAutoreg.predict_interval`: estimate prediction interval using bootstrapping.
- `skforecast.model_selection.backtesting_forecaster_intervals` perform backtesting and return prediction intervals.
 
**Changed**

 
**Fixed**


## 0.1.7 <small>Mar 19, 2021</small> { id="0.1.7" }

**Added**

- Class `ForecasterCustom`: same functionalities as `ForecasterAutoreg` but allows custom definition of predictors.
 
**Changed**

- `grid_search forecaster` adapted to work with objects `ForecasterCustom` in addition to `ForecasterAutoreg`.
 
**Fixed**
 
 
## 0.1.6 <small>Mar 14, 2021</small> { id="0.1.6" }

**Added**

- Method `get_feature_importances` to `skforecast.ForecasterAutoreg`.
- Added backtesting strategy in `grid_search_forecaster`.
- Added `backtesting_forecast` to `skforecast.model_selection`.
 
**Changed**

- Method `create_lags` return a matrix where the order of columns match the ascending order of lags. For example, column 0 contains the values of the minimum lag used as predictor.
- Renamed argument `X` to `last_window` in method `predict`.
- Renamed `ts_cv_forecaster` to `cv_forecaster`.
 
**Fixed**


## 0.1.4 <small>Feb 15, 2021</small> { id="0.1.4" }
  
**Added**

- Method `get_coef` to `skforecast.ForecasterAutoreg`.
 
**Changed**

 
**Fixed**



<!-- Links to API Reference -->
<!-- Forecasters -->
[recursive]: ../api/ForecasterRecursive.md
[ForecasterRecursive]: ../api/ForecasterRecursive.md
[ForecasterRecursiveClassifier]: ../api/ForecasterRecursiveClassifier.md
[ForecasterDirect]: ../api/ForecasterDirect.md
[ForecasterRecursiveMultiSeries]: ../api/ForecasterRecursiveMultiSeries.md
[ForecasterDirectMultiVariate]: ../api/ForecasterDirectMultiVariate.md
[ForecasterFoundation]: ../api/ForecasterFoundation.md
[ForecasterRnn]: ../api/ForecasterRnn.md
[create_and_compile_model]: ../api/ForecasterRnn.md#skforecast.deep_learning.utils.create_and_compile_model
[ForecasterStats]: ../api/ForecasterStats.md
[ForecasterEquivalentDate]: ../api/ForecasterEquivalentDate.md
[ForecasterRecursiveClassifier]: ../api/ForecasterRecursiveClassifier.md

<!-- foundation -->
[FoundationModel]: ../api/FoundationModel.md#skforecast.foundation._foundation_model.FoundationModel
[FoundationModelInfo]: ../api/FoundationModel.md#skforecast.foundation._model_info.FoundationModelInfo
[get_model_info]: ../api/FoundationModel.md#skforecast.foundation._model_info.get_model_info
[list_adapters]: ../api/FoundationModel.md#skforecast.foundation._model_info.list_adapters
[ChronosAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.ChronosAdapter
[Chronos3Adapter]: ../api/FoundationModel.md
[TimesFM25Adapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TimesFM25Adapter
[TimesFM3Adapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TimesFM3Adapter
[MoiraiAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.MoiraiAdapter
[TabICLAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TabICLAdapter
[TabPFNAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TabPFNAdapter
[T0Adapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.T0Adapter
[NoriAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.NoriAdapter
[TSICLAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TSICLAdapter
[TimestralAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TimestralAdapter
[TiRex2Adapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TiRex2Adapter
[TimeH2OAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.TimeH2OAdapter
[ChakraTSAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.ChakraTSAdapter
[CIprotoAdapter]: ../api/FoundationModel.md#skforecast.foundation._adapters.CIprotoAdapter

<!-- stats -->
[stats]: ../api/stats.md
[Arima]: ../api/stats.md#skforecast.stats._arima.Arima
[Sarimax]: ../api/stats.md#skforecast.stats._sarimax.Sarimax
[Ets]: ../api/stats.md#skforecast.stats._ets.Ets
[Arar]: ../api/stats.md#skforecast.stats._arar.Arar
[acf]: ../api/stats.md#skforecast.stats._autocorrelation.acf
[pacf]: ../api/stats.md#skforecast.stats._autocorrelation.pacf
[calculate_lag_autocorrelation]: ../api/stats.md#skforecast.stats._autocorrelation.calculate_lag_autocorrelation

<!-- model_selection -->
[model_selection]: ../api/model_selection.md

[backtesting_forecaster]: ../api/model_selection.md#skforecast.model_selection._validation.backtesting_forecaster
[grid_search_forecaster]: ../api/model_selection.md#skforecast.model_selection._search.grid_search_forecaster
[random_search_forecaster]: ../api/model_selection.md#skforecast.model_selection._search.random_search_forecaster
[bayesian_search_forecaster]: ../api/model_selection.md#skforecast.model_selection._search.bayesian_search_forecaster

[backtesting_forecaster_multiseries]: ../api/model_selection.md#skforecast.model_selection._validation.backtesting_forecaster_multiseries
[grid_search_forecaster_multiseries]: ../api/model_selection.md#skforecast.model_selection._search.grid_search_forecaster_multiseries
[random_search_forecaster_multiseries]: ../api/model_selection.md#skforecast.model_selection._search.random_search_forecaster_multiseries
[bayesian_search_forecaster_multiseries]: ../api/model_selection.md#skforecast.model_selection._search.bayesian_search_forecaster_multiseries

[backtesting_foundation]: ../api/model_selection.md#skforecast.model_selection._validation.backtesting_foundation
[bayesian_search_foundation]: ../api/model_selection.md#skforecast.model_selection._search.bayesian_search_foundation

[backtesting_stats]: ../api/model_selection.md#skforecast.model_selection._validation.backtesting_stats
[grid_search_stats]: ../api/model_selection.md#skforecast.model_selection._search.grid_search_stats
[random_search_stats]: ../api/model_selection.md#skforecast.model_selection._search.random_search_stats

[grid_search_equivalent_date]: ../api/model_selection.md#skforecast.model_selection._search.grid_search_equivalent_date

[TimeSeriesFold]: ../api/model_selection.md#skforecast.model_selection._split.TimeSeriesFold
[OneStepAheadFold]: ../api/model_selection.md#skforecast.model_selection._split.OneStepAheadFold
[BaseFold]: ../api/model_selection.md#skforecast.model_selection._split.BaseFold

<!-- feature_selection -->
[feature_selection]: ../api/feature_selection.md
[select_features]: ../api/feature_selection.md#skforecast.feature_selection.feature_selection.select_features
[select_features_multiseries]: ../api/feature_selection.md#skforecast.feature_selection.feature_selection.select_features_multiseries

<!-- preprocessing -->
[preprocessing]: ../api/preprocessing.md
[RollingFeatures]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.RollingFeatures
[RollingFeaturesClassification]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.RollingFeaturesClassification
[reshape_series_wide_to_long]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.reshape_series_wide_to_long
[reshape_series_long_to_dict]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.reshape_series_long_to_dict
[reshape_exog_long_to_dict]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.reshape_exog_long_to_dict
[reshape_series_exog_dict_to_long]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.reshape_series_exog_dict_to_long
[TimeSeriesDifferentiator]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.TimeSeriesDifferentiator
[QuantileBinner]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.QuantileBinner
[ConformalIntervalCalibrator]: ../api/preprocessing.md#skforecast.preprocessing._preprocessing.ConformalIntervalCalibrator
[create_calendar_features]: ../api/preprocessing.md#skforecast.preprocessing._calendar.create_calendar_features
[CalendarFeatures]: ../api/preprocessing.md#skforecast.preprocessing._calendar.CalendarFeatures
[calculate_distance_from_holiday]: ../api/preprocessing.md#skforecast.preprocessing._calendar.calculate_distance_from_holiday

<!-- drift_detection -->
[drift_detection]: ../api/drift_detection.md
[RangeDriftDetector]: ../api/drift_detection.md#skforecast.drift_detection._range_drift.RangeDriftDetector
[PopulationDriftDetector]: ../api/drift_detection.md#skforecast.drift_detection._population_drift.PopulationDriftDetector

<!-- metrics -->
[metrics]: ../api/metrics.md
[mean_absolute_scaled_error]: ../api/metrics.md#skforecast.metrics.mean_absolute_scaled_error
[root_mean_squared_scaled_error]: ../api/metrics.md#skforecast.metrics.root_mean_squared_scaled_error
[symmetric_mean_absolute_percentage_error]: ../api/metrics.md#skforecast.metrics.symmetric_mean_absolute_percentage_error
[calculate_coverage]: ../api/metrics.md#skforecast.metrics.calculate_coverage
[crps_from_predictions]: ../api/metrics.md#skforecast.metrics.crps_from_predictions
[crps_from_quantiles]: ../api/metrics.md#skforecast.metrics.crps_from_quantiles
[winkler_score]: ../api/metrics.md#skforecast.metrics.winkler_score
[weighted_interval_score]: ../api/metrics.md#skforecast.metrics.weighted_interval_score
[create_mean_pinball_loss]: ../api/metrics.md#skforecast.metrics.create_mean_pinball_loss
[add_y_train_argument]: ../api/metrics.md#skforecast.metrics.add_y_train_argument

<!-- plot -->
[plot]: ../api/plot.md
[set_dark_theme]: ../api/plot.md#skforecast.plot.plot.set_dark_theme
[plot_residuals]: ../api/plot.md#skforecast.plot.plot.plot_residuals
[plot_prediction_distribution]: ../api/plot.md#skforecast.plot.plot.plot_prediction_distribution
[plot_prediction_intervals]: ../api/plot.md#skforecast.plot.plot.plot_prediction_intervals
[backtesting_gif_creator]: ../api/plot.md#skforecast.plot.plot.backtesting_gif_creator
[plot_multivariate_time_series_corr]: ../api/plot.md#skforecast.plot.plot.plot_multivariate_time_series_corr

<!-- utils -->
[utils]: ../api/utils.md
[check_predict_input]: ../api/utils.md#skforecast.utils.check_predict_input
[expand_index]: ../api/utils.md#skforecast.utils.expand_index
[save_forecaster]: ../api/utils.md#skforecast.utils.save_forecaster
[load_forecaster]: ../api/utils.md#skforecast.utils.load_forecaster
[show_versions]: ../api/utils.md#skforecast.utils.show_versions
[transform_series]: ../api/utils.md#skforecast.utils.transform_series
[exog_to_direct]: ../api/utils.md#skforecast.utils.exog_to_direct
[exog_to_direct_numpy]: ../api/utils.md#skforecast.utils.exog_to_direct_numpy
[multivariate_time_series_corr]: ../api/utils.md#skforecast.utils.multivariate_time_series_corr

<!-- experimental -->
[experimental]: ../api/experimental.md
[TimeSeriesSplitter]: ../api/experimental.md#skforecast.experimental._splitter.TimeSeriesSplitter

<!-- datasets -->
[datasets]: ../api/datasets.md
[fetch_dataset]: ../api/datasets.md#skforecast.datasets.fetch_dataset
[load_demo_dataset]: ../api/datasets.md#skforecast.datasets.load_demo_dataset
[show_datasets_info]: ../api/datasets.md#skforecast.datasets.show_datasets_info

<!-- exceptions -->
[exceptions]: ../api/exceptions.md
[IgnoredArgumentWarning]: ../api/exceptions.md#skforecast.exceptions.exceptions.IgnoredArgumentWarning
[LicenseWarning]: ../api/exceptions.md#skforecast.exceptions.exceptions.LicenseWarning
[MissingExogWarning]: ../api/exceptions.md#skforecast.exceptions.exceptions.MissingExogWarning
[MissingValuesWarning]: ../api/exceptions.md#skforecast.exceptions.exceptions.MissingValuesWarning
[ResidualsUsageWarning]: ../api/exceptions.md#skforecast.exceptions.exceptions.ResidualsUsageWarning
[SaveLoadSkforecastWarning]: ../api/exceptions.md#skforecast.exceptions.exceptions.SaveLoadSkforecastWarning

<!-- OLD -->
[ForecasterAutoreg]: https://skforecast.org/0.13.0/api/forecasterautoreg
[ForecasterAutoregCustom]: https://skforecast.org/0.13.0/api/forecasterautoregcustom
[ForecasterAutoregDirect]: https://skforecast.org/0.13.0/api/forecasterautoregdirect
[ForecasterAutoregMultiSeries]: https://skforecast.org/0.13.0/api/forecastermultiseries
[ForecasterAutoregMultiSeriesCustom]: https://skforecast.org/0.13.0/api/forecastermultiseriescustom
[ForecasterAutoregMultiVariate]: https://skforecast.org/0.13.0/api/forecastermultivariate
[model_selection_multiseries]: https://skforecast.org/0.13.0/api/model_selection_multiseries
[model_selection_sarimax]: https://skforecast.org/0.13.0/api/model_selection_sarimax
[series_long_to_dict]: https://skforecast.org/0.16.0/api/preprocessing.html#skforecast.preprocessing.preprocessing.series_long_to_dict
[exog_long_to_dict]: https://skforecast.org/0.16.0/api/preprocessing.html#skforecast.preprocessing.preprocessing.exog_long_to_dict
[ForecasterSarimax]: https://skforecast.org/0.19.0/api/forecastersarimax.html
[backtesting_sarimax]: https://skforecast.org/0.19.0/api/model_selection.html#skforecast.model_selection._validation.backtesting_sarimax
[grid_search_sarimax]: https://skforecast.org/0.19.0/api/model_selection.html#skforecast.model_selection._search.grid_search_sarimax
[random_search_sarimax]: https://skforecast.org/0.19.0/api/model_selection.html#skforecast.model_selection._search.random_search_sarimax
