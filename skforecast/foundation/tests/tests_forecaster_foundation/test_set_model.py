# Unit test set_model ForecasterFoundation
# ==============================================================================
import pandas as pd

# Fixtures
from .fixtures_forecaster_foundation import FakePipeline, make_forecaster, y


def test_set_model_replaces_the_model_of_the_estimator_and_keeps_the_fit():
    """
    Test that set_model passes the model to the estimator, which predicts
    with it, returns None and keeps the forecaster fitted, with the same
    parameters and predictions.
    """
    forecaster = make_forecaster(context_length=24)
    forecaster.fit(series=y)
    predictions = forecaster.predict(steps=3)
    params = forecaster.estimator.get_params()
    pipeline = FakePipeline()

    result = forecaster.set_model(pipeline)
    predictions_new_model = forecaster.predict(steps=3)

    assert result is None
    assert forecaster.estimator.adapter._model is pipeline
    assert forecaster.estimator.get_params() == params
    assert forecaster.is_fitted is True
    assert pipeline.last_prediction_length == 3
    pd.testing.assert_frame_equal(predictions_new_model, predictions)
