# Smoke tests of the foundation backends (level 2)
# ==============================================================================
# Forecast with the real weights of the adapter selected with `--backend`,
# through the public API only, to follow the same path as a user. Only
# invariants are checked (shapes, index, finite values, and the same point
# forecast in predict and predict_interval): the predicted values change with
# every version of the backend and with the hardware.
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from skforecast.exceptions import SaveLoadSkforecastWarning
from skforecast.foundation import (
    ForecasterFoundation,
    FoundationModel,
    get_model_info,
)
from skforecast.model_selection import TimeSeriesFold, backtesting_foundation
from skforecast.utils import load_forecaster, save_forecaster

CONTEXT_LENGTH = 64
STEPS = 12
N_OBSERVATIONS = 300

# Two hourly series with trend, daily seasonality and noise, and a numeric
# exogenous variable known in the future.
rng = np.random.default_rng(123)
index = pd.date_range("2024-01-01", periods=N_OBSERVATIONS + STEPS, freq="h")
hour = index.hour.to_numpy()
exog_all = pd.DataFrame(
    {"exog_1": np.cos(2 * np.pi * hour / 24) + rng.normal(0, 0.1, len(index))},
    index=index,
)
series_all = pd.DataFrame(
    {
        "series_1": (
            50
            + 0.02 * np.arange(len(index))
            + 5 * np.sin(2 * np.pi * hour / 24)
            + 2 * exog_all["exog_1"].to_numpy()
            + rng.normal(0, 0.5, len(index))
        ),
        "series_2": (
            20
            - 0.01 * np.arange(len(index))
            + 3 * np.cos(2 * np.pi * hour / 24)
            + rng.normal(0, 0.3, len(index))
        ),
    },
    index=index,
)
series = series_all.iloc[:N_OBSERVATIONS]
exog = exog_all.iloc[:N_OBSERVATIONS]
exog_future = exog_all.iloc[N_OBSERVATIONS:]
expected_index = index[N_OBSERVATIONS:]


@pytest.fixture(scope="module")
def model(backend_config):
    """
    FoundationModel of the adapter selected with `--backend`. Shared by all
    the tests so the weights are loaded only once.
    """
    return FoundationModel(
        model_id=backend_config["model_id"], context_length=CONTEXT_LENGTH
    )


def test_model_id_is_served_by_the_adapter(model, backend_config):
    """
    Test that the `model_id` of `adapters.toml` is routed to its adapter.
    """
    assert type(model.adapter).__name__ == backend_config["adapter"]


def test_predict_output_when_single_series(model):
    """
    Test the shape, index and values of predict with a single series.
    """
    forecaster = ForecasterFoundation(estimator=model)
    forecaster.fit(series=series["series_1"])
    predictions = forecaster.predict(steps=STEPS)

    assert predictions.columns.tolist() == ["level", "pred"]
    assert (predictions["level"] == "series_1").all()
    pd.testing.assert_index_equal(
        predictions.index, expected_index, check_names=False
    )
    assert np.isfinite(predictions["pred"].to_numpy(dtype=float)).all()


@pytest.mark.parametrize("interval", [[0.1, 0.9], 0.8], ids=["list", "float"])
def test_predict_interval_output_when_single_series(model, interval):
    """
    Test the shape, index and values of predict_interval with a single
    series, that the bounds are ordered, and that `pred` is the point
    forecast of predict, obtained with the bounds as the adapter declares in
    `point_forecast_source`. The interval is passed as two quantiles and as
    a float coverage, whose levels are calculated.
    """
    forecaster = ForecasterFoundation(estimator=model)
    forecaster.fit(series=series["series_1"])
    predictions = forecaster.predict_interval(steps=STEPS, interval=interval)
    point_predictions = forecaster.predict(steps=STEPS)

    assert predictions.columns.tolist() == [
        "level", "pred", "lower_bound", "upper_bound"
    ]
    pd.testing.assert_index_equal(
        predictions.index, expected_index, check_names=False
    )
    values = predictions[["pred", "lower_bound", "upper_bound"]].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert (predictions["lower_bound"] <= predictions["upper_bound"]).all()
    pd.testing.assert_series_equal(predictions["pred"], point_predictions["pred"])


def test_predict_output_when_the_model_is_passed_by_the_user(model, backend_config):
    """
    Test that a FoundationModel created with the backend object that the
    adapter has loaded, as a user passes a fine-tuned model in `model`, is
    shared by the clone of ForecasterFoundation, which predicts the same
    values as the forecaster that loaded it.
    """
    original = ForecasterFoundation(estimator=model)
    original.fit(series=series["series_1"])
    expected = original.predict(steps=STEPS)
    backend = original.estimator.adapter._model

    estimator = FoundationModel(
        model_id=backend_config["model_id"],
        context_length=CONTEXT_LENGTH,
        model=backend,
    )
    forecaster = ForecasterFoundation(estimator=estimator)
    forecaster.fit(series=series["series_1"])
    predictions = forecaster.predict(steps=STEPS)

    assert forecaster.estimator.adapter._model is backend
    pd.testing.assert_frame_equal(predictions, expected)


def test_save_and_load_forecaster_after_predict(model, tmp_path):
    """
    Test that a forecaster saved after predict is saved without the weights
    loaded by the adapter (a small file), and that, once loaded, it loads
    them again and predicts the same values.
    """
    forecaster = ForecasterFoundation(estimator=model)
    forecaster.fit(series=series["series_1"])
    expected = forecaster.predict(steps=STEPS)
    file_name = tmp_path / "forecaster.joblib"
    save_forecaster(forecaster=forecaster, file_name=str(file_name))
    forecaster_loaded = load_forecaster(file_name=str(file_name), verbose=False)
    predictions = forecaster_loaded.predict(steps=STEPS)

    assert file_name.stat().st_size < 1_000_000
    pd.testing.assert_frame_equal(predictions, expected)


def test_save_and_load_forecaster_when_the_model_is_passed_by_the_user(
    model, backend_config, tmp_path
):
    """
    Test that a forecaster whose backend object is passed by the user in
    `model` is saved without it (a small file, with a warning), that, once
    loaded, it raises ValueError in predict, and that it predicts the same
    values after the object is passed again with `set_model`.
    """
    original = ForecasterFoundation(estimator=model)
    original.fit(series=series["series_1"])
    original.predict(steps=STEPS)  # Loads the weights
    backend = original.estimator.adapter._model
    estimator = FoundationModel(
        model_id=backend_config["model_id"],
        context_length=CONTEXT_LENGTH,
        model=backend,
    )
    forecaster = ForecasterFoundation(estimator=estimator)
    forecaster.fit(series=series["series_1"])
    expected = forecaster.predict(steps=STEPS)
    file_name = tmp_path / "forecaster.joblib"
    with pytest.warns(SaveLoadSkforecastWarning, match="is not saved with it"):
        save_forecaster(forecaster=forecaster, file_name=str(file_name))
    with pytest.warns(SaveLoadSkforecastWarning, match="was saved without the model"):
        forecaster_loaded = load_forecaster(file_name=str(file_name), verbose=False)

    assert file_name.stat().st_size < 1_000_000
    with pytest.raises(ValueError, match="was not saved"):
        forecaster_loaded.predict(steps=STEPS)

    forecaster_loaded.set_model(backend)
    predictions = forecaster_loaded.predict(steps=STEPS)

    assert forecaster_loaded.estimator.adapter._model is backend
    pd.testing.assert_frame_equal(predictions, expected)


def test_predict_output_when_multiple_series(model):
    """
    Test the shape, levels and values of predict with two series.
    """
    forecaster = ForecasterFoundation(estimator=model)
    forecaster.fit(series=series)
    predictions = forecaster.predict(steps=STEPS)

    assert len(predictions) == STEPS * 2
    assert sorted(predictions["level"].unique()) == ["series_1", "series_2"]
    for level in ["series_1", "series_2"]:
        pd.testing.assert_index_equal(
            predictions.index[predictions["level"] == level],
            expected_index,
            check_names=False,
        )
    assert np.isfinite(predictions["pred"].to_numpy(dtype=float)).all()


def test_predict_output_when_exog(model, backend_config):
    """
    Test the shape, index and values of predict with an exogenous variable,
    for the adapters that support them.
    """
    if not get_model_info(backend_config["model_id"]).allow_exog:
        pytest.skip("The adapter does not support exogenous variables.")

    forecaster = ForecasterFoundation(estimator=model)
    forecaster.fit(series=series["series_1"], exog=exog)
    predictions = forecaster.predict(steps=STEPS, exog=exog_future)

    pd.testing.assert_index_equal(
        predictions.index, expected_index, check_names=False
    )
    assert np.isfinite(predictions["pred"].to_numpy(dtype=float)).all()


def test_predict_output_when_exog_has_no_future_values(model, backend_config):
    """
    Test that, for the adapters that only use covariates with future values
    (`supports_past_only_covariates=False`), an exogenous variable without
    future values does not change the forecast: predicting with the exog
    stored in fit and no future exog gives the predictions of a forecaster
    without exog.
    """
    model_info = get_model_info(backend_config["model_id"])
    if not model_info.allow_exog:
        pytest.skip("The adapter does not support exogenous variables.")
    if model_info.supports_past_only_covariates:
        pytest.skip("The adapter uses past-only covariates.")

    forecaster = ForecasterFoundation(estimator=model)
    forecaster.fit(series=series["series_1"])
    expected = forecaster.predict(steps=STEPS)
    forecaster.fit(series=series["series_1"], exog=exog)
    with pytest.warns(Warning, match="They are ignored"):
        predictions = forecaster.predict(steps=STEPS)

    pd.testing.assert_frame_equal(predictions, expected)


def test_backtesting_foundation_output_when_two_folds(model):
    """
    Test the shape and values of the metrics and predictions of
    backtesting_foundation with two folds and two series.
    """
    forecaster = ForecasterFoundation(estimator=model)
    cv = TimeSeriesFold(steps=STEPS, initial_train_size=len(series) - 2 * STEPS)
    metrics, predictions = backtesting_foundation(
        forecaster=forecaster,
        series=series,
        cv=cv,
        metric="mean_absolute_error",
        show_progress=False,
    )

    assert len(predictions) == 2 * STEPS * 2
    assert np.isfinite(predictions["pred"].to_numpy(dtype=float)).all()
    assert np.isfinite(metrics["mean_absolute_error"].to_numpy(dtype=float)).all()


def local_weights_path(model, backend_config):
    """
    Location of the cached weights of `model_id`, as a user passes a local
    copy of them in `model`: the file of `local_weights`, or its folder when
    the adapter loads from a folder. Call it after `model` has loaded its
    weights, so that they are in the cache.
    """
    local_weights = backend_config.get("local_weights")
    if local_weights is None:
        pytest.skip("No `local_weights` in adapters.toml.")

    if local_weights.get("cache") == "tabpfn":
        from tabpfn_time_series.defaults import resolve_default_model_path

        return str(resolve_default_model_path({}, client=False)["model_path"])

    from huggingface_hub import hf_hub_download

    file = Path(
        hf_hub_download(
            local_weights.get("repo", backend_config["model_id"]),
            local_weights["file"],
            local_files_only=True,
        )
    )
    if "directory" in model.adapter.model_path_sources:
        return str(file.parent)

    return str(file)


def test_predict_output_when_the_weights_are_loaded_from_a_local_path(
    model, backend_config
):
    """
    Test that a FoundationModel whose `model` is the local path of the
    cached weights of `model_id` loads them from that path and predicts the
    same values as the FoundationModel that loads them from `model_id`.
    """
    original = ForecasterFoundation(estimator=model)
    original.fit(series=series["series_1"])
    expected = original.predict(steps=STEPS)
    path = local_weights_path(model, backend_config)

    estimator = FoundationModel(
        model_id=backend_config["model_id"],
        context_length=CONTEXT_LENGTH,
        model=path,
    )
    forecaster = ForecasterFoundation(estimator=estimator)
    forecaster.fit(series=series["series_1"])
    predictions = forecaster.predict(steps=STEPS)

    assert forecaster.estimator.adapter._model_path == path
    pd.testing.assert_frame_equal(predictions, expected)


def test_save_and_load_forecaster_when_the_weights_are_loaded_from_a_local_path(
    model, backend_config, tmp_path
):
    """
    Test that a forecaster whose weights are loaded from a local path is
    saved with the path and without the weights (a small file), and that,
    once loaded, it loads them again from the path and predicts the same
    values.
    """
    original = ForecasterFoundation(estimator=model)
    original.fit(series=series["series_1"])
    original.predict(steps=STEPS)  # Loads the weights, so they are cached
    path = local_weights_path(model, backend_config)
    estimator = FoundationModel(
        model_id=backend_config["model_id"],
        context_length=CONTEXT_LENGTH,
        model=path,
    )
    forecaster = ForecasterFoundation(estimator=estimator)
    forecaster.fit(series=series["series_1"])
    expected = forecaster.predict(steps=STEPS)
    file_name = tmp_path / "forecaster.joblib"
    save_forecaster(forecaster=forecaster, file_name=str(file_name))
    forecaster_loaded = load_forecaster(file_name=str(file_name), verbose=False)
    predictions = forecaster_loaded.predict(steps=STEPS)

    assert file_name.stat().st_size < 1_000_000
    assert forecaster_loaded.estimator.adapter._model_path == path
    pd.testing.assert_frame_equal(predictions, expected)
