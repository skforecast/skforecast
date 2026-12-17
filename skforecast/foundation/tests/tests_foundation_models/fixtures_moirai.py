# Fixtures for the tests of MoiraiAdapter
# ==============================================================================
import numpy as np


# Fake Moirai-2 forecast
# ==============================================================================
class FakeMoirai2Forecast:
    """
    Fake Moirai2Forecast for testing without uni2ts/torch.

    `predict()` returns shape `(n, 9, steps)` where
    `raw[i, q_idx, :]` equals `(q_idx + 1) / 10`.
    """

    def __init__(self):
        self.last_inputs = None
        self._last_steps = None

    class _HparamsCtx:
        def __init__(self, forecast_obj, prediction_length):
            self._obj = forecast_obj
            self._pl = prediction_length

        def __enter__(self):
            self._obj._last_steps = self._pl
            return self._obj

        def __exit__(self, *args):
            pass

    def hparams_context(self, prediction_length):
        return self._HparamsCtx(self, prediction_length)

    def predict(self, past_target):
        self.last_inputs = past_target
        n = len(past_target)
        steps = self._last_steps
        raw = np.zeros((n, 9, steps), dtype=float)
        for q_idx in range(9):
            raw[:, q_idx, :] = (q_idx + 1) / 10.0
        return raw
