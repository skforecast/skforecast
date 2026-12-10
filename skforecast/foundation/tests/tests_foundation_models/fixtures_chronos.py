# Fixtures for the tests of ChronosAdapter
# ==============================================================================
import numpy as np


# Fake Chronos-2 pipeline
# ==============================================================================
class FakePipeline:
    """
    Fake Chronos-2 pipeline for testing without torch/chronos.

    Returns quantile values equal to the quantile level itself for all steps.
    Records the last call arguments for inspection and every call in `calls`.
    """

    def __init__(self):
        self.last_inputs = None
        self.last_prediction_length = None
        self.last_quantile_levels = None
        self.last_kwargs = None
        self.calls = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kwargs):
        self.last_inputs = inputs
        self.last_prediction_length = prediction_length
        self.last_quantile_levels = quantile_levels
        self.last_kwargs = kwargs
        self.calls.append({
            "inputs": inputs,
            "prediction_length": prediction_length,
            "quantile_levels": quantile_levels,
            "kwargs": kwargs,
        })

        n_q = len(quantile_levels)
        q_values = np.array(quantile_levels, dtype=float)
        arr = np.broadcast_to(q_values, (1, prediction_length, n_q)).copy()
        mean = np.zeros((1, prediction_length))
        return [arr] * len(inputs), [mean] * len(inputs)
