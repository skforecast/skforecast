# Fixtures for the tests of Chronos3Adapter
# ==============================================================================
from .fixtures_chronos import FakePipeline


# Fake Chronos-3 pipeline
# ==============================================================================
class FakeChronos3Pipeline(FakePipeline):
    """
    Fake Chronos-3 pipeline for testing without torch/chronos.

    `Chronos3Pipeline.predict_quantiles` takes `inputs`, `prediction_length`
    and `quantile_levels`, plus keyword arguments (`cross_learning`,
    `batch_size`, `snap_integers`...) that it forwards to `predict`. It is
    the call to `predict_quantiles` that the fake of Chronos-2 records, so
    nothing is overridden.
    """
