# Fixtures for the tests of NoriAdapter
# ==============================================================================
import numpy as np


# Fake Nori regressor
# ==============================================================================
class FakeNoriRegressor:
    """
    Fake `NoriRegressor` for testing without synthefy-nori.

    `fit()` records the feature matrix (`X_`), its width (`n_features_in_`)
    and the target (`y_`). As the real backend, it accepts NaN in the features
    and rejects non-finite values in the target. `predict()` returns
    deterministic output:

    - point (`output_type` in {'mean', 'median', 'mode'}): a length-`n` array
      filled with the mean (`'mean'`) or the median (`'median'` and `'mode'`,
      which the quantile head checkpoints compute alike) of the fitted
      target. The median is not the 0.5 quantile of this fake; in the real
      backend they may also differ, depending on the data.
    - quantiles: shape `(n_quantiles, n)` where row `i` equals `quantiles[i]`,
      in the requested order and with the repeated levels, as the real
      backend. Levels outside `(0, 1)` are rejected.

    Records the last call arguments, and every call to `predict` in `calls`,
    for inspection.
    """

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.X_ = None
        self.n_features_in_ = None
        self.y_ = None
        self.last_X = None
        self.last_output_type = None
        self.last_quantiles = None
        self.calls = []

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("y must contain only finite target values")
        self.X_ = X
        self.n_features_in_ = X.shape[1]
        self.y_ = y
        return self

    def predict(self, X, *, output_type="mean", quantiles=None):
        n = len(X)
        self.last_X = X
        self.last_output_type = output_type
        self.last_quantiles = list(quantiles) if quantiles is not None else None
        self.calls.append((output_type, self.last_quantiles))

        if quantiles is None:
            fill = {
                "mean":   self.y_.mean(),
                "median": np.median(self.y_),
                "mode":   np.median(self.y_),
            }[output_type]
            return np.full(n, fill)

        if any(q <= 0.0 or q >= 1.0 for q in quantiles):
            raise ValueError("quantiles must lie strictly in (0, 1).")

        return np.tile(
            np.asarray(quantiles, dtype=float).reshape(-1, 1), (1, n)
        )


def fake_nori_module(monkeypatch, version="0.26.0"):
    """
    Patch `sys.modules` and `importlib.metadata.version` so that
    `NoriAdapter._load_model` can run without synthefy-nori installed:
    `NoriRegressor` is `FakeNoriRegressor` and `version` is read as the
    installed version of synthefy-nori. `version=None` means that the package
    has no metadata.
    """
    import importlib.metadata
    import sys
    from types import SimpleNamespace

    def fake_version(name):
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setitem(
        sys.modules, "synthefy_nori", SimpleNamespace(NoriRegressor=FakeNoriRegressor)
    )
    monkeypatch.setattr(importlib.metadata, "version", fake_version)
