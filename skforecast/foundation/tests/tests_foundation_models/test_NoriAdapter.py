# Unit test NoriAdapter
# ==============================================================================
import re
import pytest
import numpy as np
import pandas as pd
from skforecast.exceptions import MissingExogWarning
from skforecast.foundation._adapters import NoriAdapter
from skforecast.foundation._foundation_model import FoundationModel
from .fixtures_adapters import (
    y,
    exog,
    y_dict,
    y_range,
    prepare_fit_args,
    prepare_predict_args,
)
from .fixtures_nori import FakeNoriRegressor, fake_nori_module


# ==============================================================================
# Tests NoriAdapter.__init__
# ==============================================================================
def test_NoriAdapter_init_default_params():
    """
    Test that default parameter values are set correctly and class-level
    attributes are properly initialised.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    assert adapter.model_id == "Synthefy/Nori"
    assert adapter.context_length == 4096
    assert adapter.point_estimate == "mean"
    assert adapter.add_calendar_features is True
    assert adapter.n_fourier_terms == 2
    assert adapter.nori_config == {}
    assert adapter._model is None
    assert adapter.context_ is None
    assert adapter.context_exog_ is None
    assert adapter.is_fitted is False
    assert NoriAdapter.allow_exog is True


@pytest.mark.parametrize(
    "context_length",
    [0, -1, None, 1.5, "not_int"],
    ids=lambda cl: f"context_length={cl}",
)
def test_NoriAdapter_init_ValueError_when_context_length_invalid(context_length):
    """
    Test that __init__ raises ValueError for non-positive-integer
    context_length values.
    """
    with pytest.raises(
        ValueError, match=re.escape("`context_length` must be a positive integer")
    ):
        NoriAdapter(model_id="Synthefy/Nori", context_length=context_length)


def test_NoriAdapter_init_ValueError_when_point_estimate_invalid():
    """
    Test that __init__ rejects an unknown point_estimate.
    """
    with pytest.raises(
        ValueError,
        match=re.escape("`point_estimate` must be 'mean', 'median' or 'mode'"),
    ):
        NoriAdapter(model_id="Synthefy/Nori", point_estimate="bad")


def test_NoriAdapter_init_ValueError_when_add_calendar_features_not_bool():
    """
    Test that __init__ rejects a non-bool add_calendar_features.
    """
    with pytest.raises(
        ValueError, match=re.escape("`add_calendar_features` must be a bool")
    ):
        NoriAdapter(model_id="Synthefy/Nori", add_calendar_features="yes")


@pytest.mark.parametrize(
    "n_fourier_terms",
    [-1, 1.5, "x"],
    ids=lambda n: f"n_fourier_terms={n}",
)
def test_NoriAdapter_init_ValueError_when_n_fourier_terms_invalid(n_fourier_terms):
    """
    Test that __init__ rejects non-negative-integer n_fourier_terms.
    """
    with pytest.raises(
        ValueError,
        match=re.escape("`n_fourier_terms` must be a non-negative integer"),
    ):
        NoriAdapter(model_id="Synthefy/Nori", n_fourier_terms=n_fourier_terms)


# ==============================================================================
# Tests NoriAdapter.get_params / set_params
# ==============================================================================
def test_NoriAdapter_get_params_returns_expected_keys_and_values():
    """
    Test that get_params returns all expected keys, and nori_config is
    reported as None when no extra config was provided.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", context_length=1024)
    assert adapter.get_params() == {
        "model_id":              "Synthefy/Nori",
        "context_length":        1024,
        "point_estimate":        "mean",
        "add_calendar_features": True,
        "n_fourier_terms":       2,
        "nori_config":           None,
    }


def test_NoriAdapter_set_params_updates_values_and_roundtrips():
    """
    Test that set_params updates parameters and get_params reflects them.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=FakeNoriRegressor())
    adapter.set_params(
        context_length=512, point_estimate="median", n_fourier_terms=0
    )
    params = adapter.get_params()
    assert params["context_length"] == 512
    assert params["point_estimate"] == "median"
    assert params["n_fourier_terms"] == 0


def test_NoriAdapter_set_params_resets_model_only_on_loader_keys():
    """
    Test that set_params clears the loaded model when a key baked into the
    NoriRegressor changes (nori_config) but keeps it for featurization-only
    keys (context_length, point_estimate, n_fourier_terms).
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=FakeNoriRegressor())
    adapter.set_params(context_length=256, point_estimate="mode", n_fourier_terms=1)
    assert adapter._model is not None
    adapter.set_params(nori_config={"device": "cpu"})
    assert adapter._model is None


def test_NoriAdapter_set_params_no_reset_when_loader_key_value_unchanged():
    """
    Test that set_params does not reset the model when a loader key
    (model_id, nori_config) is set to its current, unchanged value.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=FakeNoriRegressor())
    adapter.set_params(model_id="Synthefy/Nori")  # same as current value
    assert adapter._model is not None


def test_NoriAdapter_set_params_ValueError_on_invalid_key():
    """
    Test that set_params raises ValueError for unknown parameters.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    with pytest.raises(
        ValueError, match=re.escape("Invalid parameter(s) for NoriAdapter")
    ):
        adapter.set_params(not_a_param=1)


@pytest.mark.parametrize(
    "params, match",
    [
        ({"context_length": 0}, "`context_length` must be a positive integer"),
        (
            {"point_estimate": "bad"},
            "`point_estimate` must be 'mean', 'median' or 'mode'",
        ),
        ({"add_calendar_features": "yes"}, "`add_calendar_features` must be a bool"),
        ({"n_fourier_terms": -1}, "`n_fourier_terms` must be a non-negative integer"),
    ],
    ids=["context_length", "point_estimate", "add_calendar_features", "n_fourier_terms"],
)
def test_NoriAdapter_set_params_ValueError_on_invalid_value(params, match):
    """
    Test that set_params validates parameter values.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    with pytest.raises(ValueError, match=re.escape(match)):
        adapter.set_params(**params)


# ==============================================================================
# Tests NoriAdapter.fit
# ==============================================================================
def test_NoriAdapter_fit_stores_context():
    """
    Test that fit stores the context and exog dicts and flips is_fitted.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    context, context_exog = prepare_fit_args(y, exog)
    adapter.fit(context, context_exog)
    assert adapter.is_fitted is True
    assert "sales" in adapter.context_
    assert "sales" in adapter.context_exog_


# ==============================================================================
# Tests NoriAdapter.predict
# ==============================================================================
def test_NoriAdapter_predict_point_forecast_shape():
    """
    Test that a point forecast returns one (steps, 1) array per series and
    forwards point_estimate to the backend.
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(
        model_id="Synthefy/Nori", model=fake, point_estimate="median"
    )
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context, context_exog)

    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps=7)
    preds = adapter.predict(
        steps=7, context=ctx, context_exog=ctx_exog, exog=future_exog, quantiles=None
    )
    assert preds["sales"].shape == (7, 1)
    assert fake.last_output_type == "median"


@pytest.mark.parametrize(
    "quantiles",
    [[0.9, 0.1, 0.5], [0.9, 0.1, 0.9]],
    ids=lambda q: f"quantiles={q}",
)
def test_NoriAdapter_predict_quantiles_shape_and_column_order(quantiles):
    """
    Test that quantile forecasts return (steps, n_quantiles) with columns in
    the requested order, also when it is not sorted or a level is repeated,
    and that the backend receives the levels as requested.
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=fake)
    context, context_exog = prepare_fit_args(y)
    adapter.fit(context, context_exog)

    ctx, ctx_exog, future_exog = prepare_predict_args(adapter, steps=5)
    preds = adapter.predict(
        steps=5,
        context=ctx,
        context_exog=ctx_exog,
        exog=future_exog,
        quantiles=quantiles,
    )
    # The fake returns each level as the value of its row.
    np.testing.assert_array_almost_equal(preds["sales"], [quantiles] * 5)
    assert fake.last_quantiles == quantiles


def test_NoriAdapter_predict_multiple_series():
    """
    Test that predict returns one array per series in multi-series mode.
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=fake)
    context, context_exog = prepare_fit_args(y_dict)
    adapter.fit(context, context_exog)

    preds = adapter.predict(
        steps=4,
        context=adapter.context_,
        context_exog=adapter.context_exog_,
        exog=None,
        quantiles=None,
    )
    assert set(preds) == {"s1", "s2"}
    assert preds["s1"].shape == (4, 1)
    assert preds["s2"].shape == (4, 1)


@pytest.mark.parametrize(
    "quantiles",
    [[0.0, 0.5], [0.5, 1.0], [-0.1], [1.2]],
    ids=lambda q: f"quantiles={q}",
)
def test_NoriAdapter_predict_ValueError_when_quantiles_out_of_range(quantiles):
    """
    Test that quantiles outside the open interval (0, 1) raise ValueError.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=FakeNoriRegressor())
    context, _ = prepare_fit_args(y)
    adapter.fit(context, None)
    err_msg = re.escape("NoriAdapter quantiles must lie strictly in (0, 1).")
    with pytest.raises(ValueError, match=err_msg):
        adapter.predict(3, adapter.context_, None, None, quantiles)


def test_NoriAdapter_predict_datetime_builds_calendar_and_fourier_features():
    """
    Test the feature count for a DatetimeIndex series: running index (1) +
    calendar features (6) + Fourier harmonics (4 per term).
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=fake, n_fourier_terms=1)
    context, _ = prepare_fit_args(y)
    adapter.fit(context, None)
    adapter.predict(3, adapter.context_, None, None, None)
    assert fake.n_features_in_ == 1 + 6 + 4


def test_NoriAdapter_predict_rangeindex_uses_index_and_fourier_only():
    """
    Test that RangeIndex series skip calendar features (running index +
    Fourier(index) only) and that known-future exog columns are appended.
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=fake)
    ctx_exog = pd.DataFrame({"temp": np.arange(50, dtype=float)})
    fut_exog = pd.DataFrame({"temp": np.arange(50, 55, dtype=float)})
    adapter.fit({"sales": y_range}, {"sales": ctx_exog})
    preds = adapter.predict(
        5, {"sales": y_range}, {"sales": ctx_exog}, {"sales": fut_exog}, None
    )
    assert preds["sales"].shape == (5, 1)
    # running index (1) + Fourier 2 terms (4) + known-future 'temp' (1)
    assert fake.n_features_in_ == 1 + 4 + 1


@pytest.mark.parametrize(
    "exog_columns, n_exog_features",
    [(["temp"], 1), (None, 0)],
    ids=lambda value: f"{value}",
)
def test_NoriAdapter_predict_past_only_exog_removed_by_FoundationModel(
    exog_columns, n_exog_features
):
    """
    Test that, through FoundationModel, the historical exog columns without
    future values are not used as features: only the known-future column is
    appended, and none when predicting without future exog. NoriAdapter has
    no filtering of its own, it relies on the one of FoundationModel.
    """
    fake = FakeNoriRegressor()
    model = FoundationModel("Synthefy/Nori", model=fake)
    ctx_exog = pd.DataFrame(
        {"temp": np.arange(50, dtype=float), "drop_me": np.zeros(50)}
    )
    fut_exog = (
        pd.DataFrame(
            {"temp": np.arange(50, 55, dtype=float)}, index=pd.RangeIndex(50, 55)
        )
        if exog_columns is not None else None
    )
    model.fit(series=y_range, exog=ctx_exog)
    with pytest.warns(MissingExogWarning, match="They are ignored"):
        preds = model.predict(steps=5, exog=fut_exog)

    assert preds.shape == (5, 2)
    # running index (1) + Fourier 2 terms (4) + known-future covariates
    assert fake.n_features_in_ == 1 + 4 + n_exog_features


def test_NoriAdapter_predict_warns_on_rangeindex():
    """
    Test that a RangeIndex series with calendar features enabled issues a
    single warning (calendar features skipped).
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=FakeNoriRegressor())
    adapter.fit({"sales": y_range}, None)
    with pytest.warns(UserWarning, match="non-DatetimeIndex"):
        adapter.predict(3, {"sales": y_range}, None, None, None)


def test_NoriAdapter_predict_ValueError_on_non_numeric_covariate():
    """
    Test that a non-numeric known-future covariate raises a clear ValueError.
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=FakeNoriRegressor())
    ctx_exog = pd.DataFrame({"cat": ["a"] * 50})
    fut_exog = pd.DataFrame({"cat": ["a", "b", "c"]})
    adapter.fit({"sales": y_range}, {"sales": ctx_exog})
    with pytest.raises(
        ValueError, match=re.escape("NoriAdapter supports only numeric covariates")
    ):
        adapter.predict(
            3, {"sales": y_range}, {"sales": ctx_exog}, {"sales": fut_exog}, None
        )


# ==============================================================================
# Tests NoriAdapter._timestamps
# ==============================================================================
def test_NoriAdapter_timestamps_ValueError_when_index_has_fewer_than_3_observations():
    """
    Test that _timestamps raises ValueError, instead of an unhandled
    TypeError, when the context has a DatetimeIndex with no freq and fewer
    than 3 observations (pandas cannot infer a frequency).
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    series = pd.Series(
        data=[1.0, 2.0],
        index=pd.DatetimeIndex(["2020-01-01", "2020-01-03"]),
        name="sales",
    )

    err_msg = re.escape("Could not infer a frequency from `index`.")
    with pytest.raises(ValueError, match=err_msg):
        adapter._timestamps(series, offset=1, n=3)


def test_NoriAdapter_timestamps_ValueError_when_index_is_irregularly_spaced():
    """
    Test that _timestamps raises ValueError, instead of an unhandled
    TypeError, when the context has an irregularly spaced DatetimeIndex
    with no freq (pandas cannot infer a frequency).
    """
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    series = pd.Series(
        data=[1.0, 2.0, 3.0],
        index=pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-10"]),
        name="sales",
    )

    err_msg = re.escape("Could not infer a frequency from `index`.")
    with pytest.raises(ValueError, match=err_msg):
        adapter._timestamps(series, offset=1, n=3)


# ==============================================================================
# Tests NoriAdapter._load_model
# ==============================================================================
def test_NoriAdapter_load_model_noop_when_already_set():
    """
    Test that _load_model is a no-op when a model is already present.
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=fake)
    adapter._load_model()
    assert adapter._model is fake


def test_NoriAdapter_load_model_ImportError_when_backend_missing(monkeypatch):
    """
    Test that predict raises ImportError with an install hint when the
    synthefy-nori backend is not installed.
    """
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "synthefy_nori":
            raise ImportError("no module named synthefy_nori")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    adapter.fit({"sales": y}, None)
    err_msg = re.escape(
        "synthefy-nori is required for NoriAdapter. "
        'Install it with `pip install "synthefy-nori>=0.26"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter.predict(3, {"sales": y}, None, None, None)


@pytest.mark.parametrize(
    "installed", ["0.25.0", "0.23.1"], ids=lambda v: f"synthefy-nori={v}"
)
def test_NoriAdapter_load_model_ImportError_when_backend_too_old(
    monkeypatch, installed
):
    """
    Test that _load_model raises an ImportError with the upgrade command
    when the installed synthefy-nori is older than 0.26, without creating
    the model.
    """
    fake_nori_module(monkeypatch, version=installed)
    adapter = NoriAdapter(model_id="Synthefy/Nori")

    err_msg = re.escape(
        f"NoriAdapter requires `synthefy-nori>=0.26`, but synthefy-nori "
        f"{installed} is installed. Upgrade with "
        f'`pip install -U "synthefy-nori>=0.26"`.'
    )
    with pytest.raises(ImportError, match=err_msg):
        adapter._load_model()
    assert adapter._model is None


@pytest.mark.parametrize(
    "installed", ["0.26.0", "0.27.0", None], ids=lambda v: f"synthefy-nori={v}"
)
def test_NoriAdapter_load_model_when_backend_version_is_accepted(
    monkeypatch, installed
):
    """
    Test that _load_model accepts synthefy-nori 0.26.0, a later version and
    a package without metadata (`None`, where the version check is skipped).
    """
    fake_nori_module(monkeypatch, version=installed)
    adapter = NoriAdapter(model_id="Synthefy/Nori")
    adapter._load_model()

    assert isinstance(adapter._model, FakeNoriRegressor)


def test_NoriAdapter_load_model_passes_model_id_as_checkpoint(monkeypatch):
    """
    Test that _load_model forwards `model_id` as the `model` argument, since
    synthefy-nori has no default checkpoint and accepts raw repo ids.
    """
    fake_nori_module(monkeypatch)

    adapter = NoriAdapter(model_id="Synthefy/Nori-30M")
    adapter._load_model()

    assert adapter._model.init_kwargs == {"model": "Synthefy/Nori-30M"}


@pytest.mark.parametrize(
    "nori_config, expected",
    [
        ({"model": "nori-6m"}, {"model": "nori-6m"}),
        (
            {"model_path": "/path/to/model.pt"},
            {"model_path": "/path/to/model.pt", "model": "Synthefy/Nori"},
        ),
        ({"device": "cpu"}, {"device": "cpu", "model": "Synthefy/Nori"}),
    ],
    ids=["model", "model_path", "other_config"],
)
def test_NoriAdapter_load_model_nori_config_overrides_model_id(
    nori_config, expected, monkeypatch
):
    """
    Test that `model` in `nori_config` overrides `model_id`, that other keys
    are forwarded verbatim, and that `nori_config` is not mutated.
    """
    fake_nori_module(monkeypatch)

    original_config = dict(nori_config)
    adapter = NoriAdapter(model_id="Synthefy/Nori", nori_config=nori_config)
    adapter._load_model()

    assert adapter._model.init_kwargs == expected
    assert adapter.nori_config == original_config


def test_NoriAdapter_predict_drops_rows_with_nan_target_before_fit():
    """
    Test that context rows whose target is NaN are dropped before the
    in-context fit, so the regressor receives only the valid rows, and that
    the forecast horizon is predicted in full.
    """
    fake = FakeNoriRegressor()
    adapter = NoriAdapter(model_id="Synthefy/Nori", model=fake)
    y_nan = y.copy()
    y_nan.iloc[[3, 10, 11]] = np.nan
    context, context_exog = prepare_fit_args(y_nan)
    adapter.fit(context, context_exog)

    preds = adapter.predict(
        steps=4,
        context=adapter.context_,
        context_exog=adapter.context_exog_,
        exog=None,
        quantiles=None,
    )
    expected_y = y.drop(y.index[[3, 10, 11]]).to_numpy(dtype=float)
    np.testing.assert_array_almost_equal(fake.y_, expected_y)
    # The running index of the remaining rows keeps their position in time.
    np.testing.assert_array_equal(
        fake.X_[:, 0], np.delete(np.arange(len(y)), [3, 10, 11])
    )
    assert preds["sales"].shape == (4, 1)


@pytest.mark.parametrize(
    "nan_rows",
    [[0, 1, 2], [7, 20, 33], [48, 49], list(range(50))],
    ids=["start", "scattered", "end", "whole_column"],
)
def test_NoriAdapter_predict_keeps_rows_with_nan_covariates(nan_rows):
    """
    Test that the context rows with NaN in a covariate reach the in-context
    fit with their NaN, also when the covariate has no observed value in the
    context, and that only the rows whose target is NaN are dropped. The NaN
    in the forecast horizon are passed to the regressor too.
    """
    fake = FakeNoriRegressor()
    model = FoundationModel("Synthefy/Nori", model=fake, n_fourier_terms=0)
    idx = pd.date_range("2020-01-01", periods=50, freq="D")
    series = pd.Series(np.arange(50, dtype=float), index=idx, name="sales")
    series.iloc[[5, 20]] = np.nan
    ctx_exog = pd.DataFrame(
        {"temp": np.arange(100, 150, dtype=float), "holiday": 1.0}, index=idx
    )
    ctx_exog.iloc[nan_rows, 0] = np.nan
    fut_exog = pd.DataFrame(
        {"temp": [150.0, np.nan, 152.0], "holiday": 0.0},
        index=pd.date_range("2020-02-20", periods=3, freq="D"),
    )

    model.fit(series=series, exog=ctx_exog)
    model.predict(steps=3, exog=fut_exog)

    observed_rows = np.delete(np.arange(50), [5, 20])
    expected_temp = np.arange(100, 150, dtype=float)
    expected_temp[nan_rows] = np.nan
    np.testing.assert_array_equal(fake.y_, observed_rows)
    np.testing.assert_array_equal(fake.X_[:, 0], observed_rows)
    np.testing.assert_array_equal(fake.X_[:, -2], expected_temp[observed_rows])
    np.testing.assert_array_equal(fake.X_[:, -1], np.ones(48))
    np.testing.assert_array_equal(fake.last_X[:, -2], [150.0, np.nan, 152.0])


# Tests NoriAdapter with the location of the weights in `model`
# ==============================================================================
@pytest.mark.parametrize("nori_config", [{"model": "nori-6m"}, {"model_path": "a.pt"}])
def test_NoriAdapter_ValueError_when_nori_config_also_sets_the_weights(
    tmp_path, nori_config
):
    """
    Test that NoriAdapter raises a ValueError when `nori_config` sets `model`
    or `model_path` and `model` holds the location of the weights, at
    construction and in set_params.
    """
    err_msg = re.escape(
        f"The weights are loaded from the location passed in `model` "
        f"('my-user/my-nori'), so `nori_config` cannot also set "
        f"{sorted(nori_config)}. Remove them from `nori_config`."
    )
    with pytest.raises(ValueError, match=err_msg):
        NoriAdapter("Synthefy/Nori", model="my-user/my-nori", nori_config=nori_config)
    adapter = NoriAdapter("Synthefy/Nori", model="my-user/my-nori")
    with pytest.raises(ValueError, match=err_msg):
        adapter.set_params(nori_config=nori_config)
    assert adapter.nori_config == {}


@pytest.mark.parametrize("location", ["file", "repository"], ids=lambda x: x)
def test_NoriAdapter_load_model_loads_the_weights_from_the_location_passed_in_model(
    monkeypatch, tmp_path, location
):
    """
    Test that _load_model forwards a checkpoint file passed in `model` as
    `model_path` (with `model_id` as `model`, which NoriRegressor requires),
    and a Hugging Face repository as `model`.
    """
    fake_nori_module(monkeypatch)
    if location == "file":
        checkpoint = tmp_path / "nori.pt"
        checkpoint.write_bytes(b"")
        model = str(checkpoint)
        expected = {"model_path": model, "model": "Synthefy/Nori"}
    else:
        model = "my-user/my-nori"
        expected = {"model": model}

    adapter = NoriAdapter("Synthefy/Nori", model=model)
    adapter._load_model()

    assert adapter._model.init_kwargs == expected
