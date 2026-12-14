# Fixtures for the tests of NoriAdapter
# ==============================================================================
import numpy as np


# Fake Nori regressor
# ==============================================================================
class FakeNoriRegressor:
    """
    Fake `NoriRegressor` for testing without synthefy-nori.

    `fit()` records the feature-matrix width (`n_features_in_`) and the target
    (`y_`). `predict()` returns deterministic output:

    - point (`output_type` in {'mean', 'median', 'mode'}): a length-`n` array
      filled with the mean (`'mean'`) or the median (`'median'` and `'mode'`,
      which the quantile head checkpoints compute alike) of the fitted
      target. As in the real backend, the median is not the 0.5 quantile.
    - quantiles: shape `(n_quantiles, n)` where row `i` equals `quantiles[i]`,
      making quantile column-order assertions trivial.

    Records the last call arguments, and every call to `predict` in `calls`,
    for inspection.
    """

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.n_features_in_ = None
        self.y_ = None
        self.last_output_type = None
        self.last_quantiles = None
        self.calls = []

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X, *, output_type="mean", quantiles=None):
        n = len(X)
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

        return np.tile(
            np.asarray(quantiles, dtype=float).reshape(-1, 1), (1, n)
        )
