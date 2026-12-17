# Introduction to forecasting

This page explains the concepts behind forecasting with machine learning: how a time series becomes a training table, how to predict several steps ahead, which types of models exist and how to evaluate them with backtesting.

## Time series and forecasting

A **time series** is a sequence of data arranged chronologically and spaced at equal or irregular intervals. The **forecasting** process consists of predicting the future value of a time series, either by modeling the series solely based on its past behavior (autoregressive) or by incorporating other external variables.

## Machine learning for forecasting { #machine-learning-for-forecasting }

To apply machine learning models to forecasting problems, the **time series needs to be transformed into a matrix** where each value is associated with a specific time window (known as **lags**) that precedes it. In the context of time series, a lag with respect to a time step *t* is defined as the value of the series at previous time steps. For instance, lag 1 represents the value at time step *t-1*, while lag *m* represents the value at time step *t-m*.

This transformation is essential for machine learning models to **capture the dependencies and patterns** that exist between past and future values in a time series. By using lags as input features, machine learning models can learn from the past and make predictions about future values. The number of **lags** used as input features in the matrix is an **important hyperparameter** that needs to be carefully tuned to obtain the best performance of the model.

Once data have been rearranged into this matrix, or training table, any regression model can be trained to predict the next value (step) of the series. During model training, every row is considered a separate data instance, where the values of the lags are the predictors and the value of the series that follows them is the target. To predict the next value, the last values of the series form a new row, and the trained model predicts from it.

In skforecast, this work is done by a **forecaster**: an object that wraps the regression model, builds the training table from the series, trains the model and builds the rows needed to predict (see [Forecasters](#forecasters)).

<div class="skf-anim-embed">
  <iframe src="../animations/training-matrix.html" title="Animation: a time series is transformed into a training table of lags, a model is trained and it predicts the next value" loading="lazy" allowfullscreen></iframe>
</div>

This transformation also allows including [exogenous variables](#exogenous-variables-features).


## Multi-step forecasting { #multi-step-forecasting }

When working with time series, it is seldom needed to predict only the next element in the series (*t+1*). Instead, the most common goal is to predict a whole future interval (*t+1, ..., t+n*) or a far point in time (*t+n*). Several strategies allow generating this type of prediction. The two most common ones, recursive and direct, differ in how many models they train and in whether they reuse their own predictions:

| | Recursive | Direct |
|:--|:--|:--|
| Models trained | One | One per step to predict |
| Predictions used as lags | Yes: errors can accumulate from step to step | No: errors do not accumulate |
| Cost | Lower: a single training | Higher: the number of models grows with the number of steps |


### Recursive multi-step forecasting { #recursive-multi-step-forecasting }

A model trained as described above predicts only the next value of the series. To predict several steps, **recursive forecasting** (also known as recursive multi-step forecasting) applies that single model once per step. The lags of the second step include the first step, whose real value is not yet known, so the prediction takes its place: **each new prediction is used as a lag to predict the next step**. In exchange, an error in one prediction can be inherited by the steps that follow, which is known as **error accumulation**. The `ForecasterRecursive` class automates this process.

<div class="skf-anim-embed" style="--skf-ratio: 0.4375">
  <iframe src="../animations/recursive-forecasting.html" title="Animation: recursive multi-step forecasting, a single model predicts three days using its own previous predictions as lags" loading="lazy" allowfullscreen></iframe>
</div>

**User guide:** [Recursive multi-step forecasting](../user_guides/autoregressive-forecaster.ipynb)


### Direct multi-step forecasting { #direct-multi-step-forecasting }

Direct multi-step forecasting consists of **training a different model for each step** of the forecast horizon. For example, to predict the next 3 values of a time series, 3 different models are trained, one for each step. All of them receive the same lags, the last observed values of the series (the last window), so no prediction is used as a lag, errors do not accumulate from one step to the next and the **predictions are independent of each other**. In exchange, there are as many models to train as steps, and the number of steps is set when the forecaster is created. This entire process is automated in the `ForecasterDirect` class.

<div class="skf-anim-embed">
  <iframe src="../animations/direct-forecasting.html" title="Animation: direct multi-step forecasting, three models predict one day each from the same lags" loading="lazy" allowfullscreen></iframe>
</div>

The series of these animations follows an exact pattern (each value is the value 3 days earlier plus 5), so both strategies learn it and return the same predictions. With real data they usually differ, and which one is more accurate depends on the series.

**User guide:** [Direct multi-step forecasting](../user_guides/direct-multi-step-forecasting.ipynb)


### Multiple output forecasting

Some models, such as foundation models and recurrent neural networks, **predict the whole horizon in a single pass**. This is how `ForecasterFoundation` and `ForecasterRnn` work.

**User guides:** [Forecasting with foundation models](../user_guides/foundation-forecasting-models.ipynb) and [Forecasting with deep learning](../user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb)


## Exogenous variables { #exogenous-variables-features }

Exogenous variables, also called exogenous features, are predictors other than the series itself, such as calendar, weather or price variables, and **their future values must be known** for the forecast horizon. Including them can **enhance the accuracy of forecasts**.

In skforecast, exogenous variables can be included as predictors in most forecasters (see the [table of forecasters](#forecasters)). They must be provided both when training and when predicting.

<div class="skf-anim-embed" style="--skf-ratio: 0.515625">
  <iframe src="../animations/exogenous-variables.html" title="Animation: an exogenous variable is one more column of the training table, and its future values are needed to predict" loading="lazy" allowfullscreen></iframe>
</div>

**User guide:** [Exogenous variables](../user_guides/exogenous-variables.ipynb)


## Forecasting with statistical models

While machine learning models require transforming the time series into a matrix of lags, **statistical models** such as **ARIMA**, **SARIMAX**, and **ETS** operate directly on the time series data. These models are based on well-established statistical theory and have been widely used for decades in forecasting applications.

Key characteristics of statistical models:

- **No matrix transformation required:** They work directly with the sequential structure of the time series.

- **Interpretable parameters:** The model coefficients have clear statistical meaning.

- **Built-in uncertainty quantification:** Prediction intervals are derived from the model's probabilistic framework.

- **Automatic parameter selection:** Algorithms like **AutoARIMA** can automatically find optimal hyperparameters using information criteria (AIC, BIC).

Statistical models are particularly well-suited for **univariate forecasting** with clear trend and seasonal patterns, and when **interpretability** is a priority. However, they may struggle with highly complex, non-linear relationships where machine learning approaches excel.

The `ForecasterStats` class in skforecast provides a unified interface for statistical models, allowing them to be used with the same API as machine learning forecasters, including backtesting and hyperparameter tuning capabilities.

**User guide:** [Forecasting with statistical models](../user_guides/forecasting-statistical-models.ipynb)


## Global forecasting models { #global-forecasting-models }

**Univariate time series forecasting** focuses on modeling a single time series as a linear or nonlinear function of its own past values (lags), using historical observations to predict future ones.

**Global forecasting** builds a single predictive model that considers all time series simultaneously. This approach seeks to **learn the shared patterns that underlie the different series**, helping to reduce the influence of noise present in individual time series. It is computationally efficient, easier to maintain, and often yields more robust generalization across series.

<div class="skf-anim-embed">
  <iframe src="../animations/global-forecasting.html" title="Animation: local and global forecasting models" loading="lazy" allowfullscreen></iframe>
</div>

Skforecast implements several strategies to build global forecasting models. A comparison of all of them is available in the [Global forecasting overview](../user_guides/global-forecasting-overview.md).

### Independent multi-series forecasting

In **independent multi-series forecasting**, a single model is trained using all time series, but each series is treated independently: past values of one series are not used to predict another. Modeling them together is still beneficial when the series share similar temporal dynamics. For example, sales of products A and B in the same store may not be directly related, but both are influenced by the same underlying store-level patterns. To predict the next *n* steps, the strategy of [recursive multi-step forecasting](#recursive-multi-step-forecasting) is applied.

The `ForecasterRecursiveMultiSeries` class covers this process.

**User guide:** [Independent multi-series forecasting](../user_guides/independent-multi-time-series-forecasting.ipynb)

### Dependent multi-series forecasting (multivariate time series)

In **dependent multi-series forecasting** (also known as **multivariate time series forecasting**), all series are modeled jointly under the assumption that each series depends not only on its own past values, but also on the past values of the other series. A typical example is the set of sensor readings (such as flow, temperature, and pressure) collected from an industrial machine like a compressor, where the variables influence each other over time.

Using the `ForecasterDirectMultiVariate` class, it is possible to easily build machine learning models for **multivariate forecasting**.

**User guide:** [Dependent multi-series forecasting (multivariate forecasting)](../user_guides/dependent-multi-series-multivariate-forecasting.ipynb)

### Forecasting with foundation models

**Foundation models**, such as Chronos-3, TimesFM or Moirai 2.0, are pre-trained on large collections of time series from many domains. They forecast any number of series in a single call **without training** (zero-shot), which makes them a strong option even for short or new series. In exchange, they need more computing resources to predict, usually a GPU.

The `ForecasterFoundation` class integrates them with the rest of skforecast, so they can be backtested and compared with any other forecaster.

**User guides:** [Forecasting with foundation models](../user_guides/foundation-forecasting-models.ipynb), [Supported foundation models](../user_guides/foundation-models-catalog.md) and [Benchmark of foundation models](../user_guides/foundation-models-benchmark.md)

### Forecasting with deep learning

**Deep learning** models, such as recurrent neural networks (RNN and LSTM), can learn **non-linear relationships and complex temporal patterns** from several series at once, but they need more data and more tuning than the other options.

Using the `ForecasterRnn` class, it is possible to easily build machine learning models using **deep learning**.

**User guide:** [Forecasting with deep learning](../user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb)


## Classification forecasting { #forecasting-classification }

While time series forecasting is predominantly treated as a regression problem, where the goal is to predict a continuous numerical value (e.g., temperature, sales units, price), there are scenarios where the objective is to predict a **categorical variable** or a discrete state. This approach is known as **classification forecasting**.

In this context, the time series transformation into a matrix of lags remains exactly the same as in regression. The key difference lies in the target variable, which represents a class or label rather than a continuous number.

Common use cases include:

- **Directional prediction:** Predicting whether a stock price will go "Up" or "Down" (Binary classification).

- **Event detection:** Predicting if a system will be in a "Normal", "Warning", or "Critical" state (Multi-class classification).

- **Threshold crossing:** Forecasting if electricity demand will exceed a specific limit (Binary classification).

The `ForecasterRecursiveClassifier` class in skforecast is designed specifically to handle these scenarios, allowing users to apply standard scikit-learn classifiers to time series problems.

**User guide:** [Classification forecasting](../user_guides/autoregressive-classification-forecasting.ipynb)


## Forecasters { #forecasters }

In the skforecast library, a **Forecaster** object is a comprehensive **container that provides the essential functionality and methods** necessary to train a forecasting model and generate predictions for future time periods.

There are **several types of forecasters**, each suited to a different combination of data and modeling strategy. These include single or multiple time series, direct or recursive strategies, and statistical models (ARIMA and ETS) as well as foundation models and deep learning (RNN/LSTM). All forecaster types share a unified API for training, prediction, and validation, and they support [**probabilistic forecasting**](../user_guides/probabilistic-forecasting-overview.md).

| Forecaster | Estimator | Series | Strategy | Exog | Window features | Differentiation |
|:--|:--|:--:|:--:|:--:|:--:|:--:|
|[ForecasterRecursive]| scikit-learn compatible regressor | single | recursive | ✔️ | ✔️ | ✔️ |
|[ForecasterDirect]| scikit-learn compatible regressor | single | direct | ✔️ | ✔️ | ✔️ |
|[ForecasterRecursiveMultiSeries]| scikit-learn compatible regressor | multiple | recursive | ✔️ | ✔️ | ✔️ |
|[ForecasterDirectMultiVariate]| scikit-learn compatible regressor | multiple | direct | ✔️ | ✔️ | ✔️ |
|[ForecasterFoundation]| pre-trained, zero-shot | single or multiple | multi-output | ✔️ | | |
|[ForecasterStats]| Arima, Sarimax, Ets, Arar | single | recursive | ✔️ | | |
|[ForecasterRnn]| Keras model (RNN/LSTM) | single or multiple | multi-output | ✔️ | | |
|[ForecasterRecursiveClassifier]| scikit-learn compatible classifier | single | recursive | ✔️ | ✔️ | |
|[ForecasterEquivalentDate]| Rule-based (baseline) | single | recursive | | | |

[ForecasterRecursive]: ../user_guides/autoregressive-forecaster.ipynb
[ForecasterDirect]: ../user_guides/direct-multi-step-forecasting.ipynb
[ForecasterRecursiveMultiSeries]: ../user_guides/independent-multi-time-series-forecasting.ipynb
[ForecasterDirectMultiVariate]: ../user_guides/dependent-multi-series-multivariate-forecasting.ipynb
[ForecasterFoundation]: ../user_guides/foundation-forecasting-models.ipynb
[ForecasterStats]: ../user_guides/forecasting-statistical-models.ipynb
[ForecasterRnn]: ../user_guides/forecasting-with-deep-learning-rnn-lstm.ipynb
[ForecasterRecursiveClassifier]: ../user_guides/autoregressive-classification-forecasting.ipynb
[ForecasterEquivalentDate]: ../user_guides/forecasting-baseline.ipynb

The name of each forecaster links to its user guide. Not sure which one to use? [Which forecaster should I use?](../quick-start/choose-a-forecaster.md) gives you the script of your first comparison. To see how these model families compare on real data, read [Comparing forecasting models](../user_guides/comparing-forecasting-models.ipynb).

To understand what can be done when initializing a forecaster with **skforecast** visit [Forecaster parameters](../quick-start/forecaster-parameters.md) and [Forecaster attributes](../quick-start/forecaster-attributes.ipynb).


## Backtesting forecasting models { #backtesting-forecasting-models }

In time series forecasting, the process of *backtesting* consists of **evaluating the performance** of a predictive model by applying it retrospectively to **historical data**. Therefore, it is a special type of cross-validation applied to the previous period(s).

Its purpose is to estimate how the model would have performed in the past, on data it had not seen, while **respecting the temporal order** of the series.

In backtesting, the point from which forecasts are made (the forecast origin) moves forward in time, which is why it is also known as rolling origin evaluation, time series cross-validation or walk-forward validation. The strategies below differ in whether, and how, the model is retrained as the origin advances.


### Backtesting without refit

Backtesting without refit is a strategy where the **model is trained only once** and used sequentially without updating it, following the temporal order of the data. This approach is advantageous as it is much faster than other methods that require retraining the model each time. However, the model may lose its predictive power over time as it does not incorporate the latest information available.

<figure markdown="span" class="skf-figure">
![Animation of backtesting without refit: the model is trained once and the test window moves forward fold by fold](../img/time-series-backtesting-forecasting-no-refit.gif){ width="1080" height="480" loading="lazy" style="width: 650px;" }
<figcaption>Backtesting without refit</figcaption>
</figure>


### Backtesting with refit and increasing training size (expanding window) { #backtesting-with-refit-and-increasing-training-size-fixed-origin }

In this approach, the **model is trained before making predictions each time**, and all available data up to that point is used in the training process. This differs from standard cross-validation, where the data is randomly distributed between training and validation sets.

The training set grows with each fold while the temporal order of the data is preserved. This scheme is also known as backtesting with an expanding window.

<figure markdown="span" class="skf-figure">
![Animation of backtesting with refit and an expanding training window](../img/time-series-backtesting-forecasting-with-refit.gif){ width="1080" height="480" loading="lazy" style="width: 650px;" }
<figcaption>Backtesting with refit and increasing training size (expanding window)</figcaption>
</figure>


### Other strategies: rolling origin, intermittent refit, gap and fold stride

The two strategies above can be adapted to most use cases:

- **Fixed training size (rolling origin)**: the model is retrained with a fixed-size window of the most recent observations, which moves forward with each fold. It is useful when old data is no longer representative of the series.

- **Intermittent refit**: the model is retrained every *n* folds, for example a model that is updated weekly but generates daily forecasts. It usually achieves a good balance between the cost of retraining and avoiding model degradation.

- **Gap**: a time gap is left between the training and test sets, to replicate a scenario where predictions cannot be made immediately after the end of the training data.

- **Fold stride**: controls how far the test set moves forward between folds, for example to forecast the next 30 days every 7 days.

**User guide:** [Backtesting](../user_guides/backtesting.ipynb), with an animation and the code of each strategy.


### Which strategy should I use?

To ensure an accurate evaluation of your model and gain confidence in its predictive performance on new data, it is critical to employ an **appropriate backtesting strategy**. The choice depends on the use case, the available computing resources and the time interval between predictions, which determine the **prediction horizon** and the **refit strategy**.

A [comparison of four refit strategies](../user_guides/backtesting.ipynb#which-strategy-should-i-use) on two series, a stable one and one that grows over time, with a LightGBM regressor, shows that:

- **The cost grows with the number of trainings**: retraining at every fold takes 70 to 90 times longer than training once.

- **The benefit depends on the series**: with a stable pattern, retraining does not change the error beyond noise. When the level of the series changes over time, it reduces the error by about a quarter, since gradient boosting models do not extrapolate beyond the values seen in training.

- **Intermittent refit gets most of the benefit**: retraining every 30 days achieves the same error as retraining every day, in a fraction of the time.

- **It also depends on the model**: with a linear model (ridge regression) on the same lags, the differences between strategies are below 1% in both series.

!!! tip

    **Best practice:** The reliability of backtesting results depends on how well the setup mirrors the real-world use case. The closer the backtesting process is to the actual conditions under which the model will operate (prediction horizon, refit frequency and data availability), the more trustworthy the estimated performance metrics will be.


## Next steps

- [Quick start](../quick-start/quick-start-skforecast.ipynb): train a forecaster and predict in a few lines.
- [Which forecaster should I use?](../quick-start/choose-a-forecaster.md): a few questions about your data give you the script of your first comparison.
- [Backtesting](../user_guides/backtesting.ipynb): every strategy above, with code.
- [Probabilistic forecasting](../user_guides/probabilistic-forecasting-overview.md): prediction intervals and distributions.
