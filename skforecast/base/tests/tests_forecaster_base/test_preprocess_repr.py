# Unit test _preprocess_repr ForecasterBase
# ==============================================================================
import pytest
import numpy as np
import pandas as pd
import sklearn
from packaging import version
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from skforecast.recursive import ForecasterRecursiveMultiSeries

# Fixtures
np.random.seed(1)
n_cols = 60
n_data = 10
data = np.random.normal(loc = 0, scale = 1, size = (n_data, n_cols))
cols = [f"col_{i}" for i in range(n_cols)]
exog_cols = [f"exog_{i}" for i in range(n_cols)]
index = pd.date_range(start = "2000-01-01", periods = n_data, freq = "MS")

series_dict = pd.DataFrame(data, columns = cols, index = index).to_dict(orient = 'series')
exog = pd.DataFrame(data, columns = exog_cols, index = index)


@pytest.mark.parametrize("transformer_series", 
                         [StandardScaler(), 
                          {k: StandardScaler() for k in list(series_dict.keys()) + ['_unknown_level']}], 
                         ids = ['single_scaler', 'dict_scalers_60_cols'])
def test_output_preprocess_repr(transformer_series):
    """
    Test matrix of lags created properly when lags is 3, steps is 1 and y is
    np.arange(10).
    """    
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=2, transformer_series=transformer_series
    )
    forecaster.fit(series=series_dict, exog=exog)
    results = forecaster._preprocess_repr(
                  estimator          = forecaster.estimator, 
                  training_range_    = forecaster.training_range_, 
                  series_names_in_   = forecaster.series_names_in_, 
                  exog_names_in_     = forecaster.exog_names_in_, 
                  transformer_series = forecaster.transformer_series
              )

    expected = [
        "{'copy_X': True, 'fit_intercept': True, 'n_jobs': None, 'positive': False}",
        "'col_0': ['2000-01-01', '2000-10-01'], 'col_1': ['2000-01-01', '2000-10-01'], 'col_2': ['2000-01-01', '2000-10-01'], 'col_3': ['2000-01-01', '2000-10-01'], 'col_4': ['2000-01-01', '2000-10-01'], ..., 'col_55': ['2000-01-01', '2000-10-01'], 'col_56': ['2000-01-01', '2000-10-01'], 'col_57': ['2000-01-01', '2000-10-01'], 'col_58': ['2000-01-01', '2000-10-01'], 'col_59': ['2000-01-01', '2000-10-01']",
        "col_0, col_1, col_2, col_3, col_4, col_5, col_6, col_7, col_8, col_9, col_10, col_11, col_12, col_13, col_14, col_15, col_16, col_17, col_18, col_19, col_20, col_21, col_22, col_23, col_24, ..., col_35, col_36, col_37, col_38, col_39, col_40, col_41, col_42, col_43, col_44, col_45, col_46, col_47, col_48, col_49, col_50, col_51, col_52, col_53, col_54, col_55, col_56, col_57, col_58, col_59",
        "exog_0, exog_1, exog_2, exog_3, exog_4, exog_5, exog_6, exog_7, exog_8, exog_9, exog_10, exog_11, exog_12, exog_13, exog_14, exog_15, exog_16, exog_17, exog_18, exog_19, exog_20, exog_21, exog_22, exog_23, exog_24, ..., exog_35, exog_36, exog_37, exog_38, exog_39, exog_40, exog_41, exog_42, exog_43, exog_44, exog_45, exog_46, exog_47, exog_48, exog_49, exog_50, exog_51, exog_52, exog_53, exog_54, exog_55, exog_56, exog_57, exog_58, exog_59",
        "StandardScaler()"
    ]
    if version.parse(sklearn.__version__) >= version.parse("1.7.0"):
        expected[0] = expected[0][:-1] + ", 'tol': 1e-06}"
    if isinstance(transformer_series, dict):
        expected[-1] = "'col_0': StandardScaler(), 'col_1': StandardScaler(), 'col_2': StandardScaler(), 'col_3': StandardScaler(), 'col_4': StandardScaler(), ..., 'col_56': StandardScaler(), 'col_57': StandardScaler(), 'col_58': StandardScaler(), 'col_59': StandardScaler(), '_unknown_level': StandardScaler()"

    for r, e in zip(results, expected):
        assert r == e


def test_preprocess_repr_as_html_with_categorical_features():
    """
    Test _preprocess_repr with as_html=True adds CAT badge to categorical
    features and html-escapes names.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=2
    )
    exog_names = ['num_feat', 'cat_feat']
    cat_names = ['cat_feat']

    _, _, _, exog_html, _ = forecaster._preprocess_repr(
        exog_names_in_=exog_names,
        categorical_features_names_in_=cat_names,
        as_html=True,
    )

    assert 'num_feat' in exog_html
    assert '>CAT</span>' in exog_html
    assert 'cat_feat' in exog_html
    # CAT badge only on cat_feat, not on num_feat
    num_idx = exog_html.index('num_feat')
    cat_idx = exog_html.index('cat_feat')
    assert exog_html[num_idx:cat_idx].count('>CAT</span>') == 0


def test_preprocess_repr_as_html_truncation_uses_styled_ellipsis():
    """
    Test _preprocess_repr with as_html=True and >50 exog names uses styled
    ellipsis instead of plain '...'.
    """
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=2
    )
    exog_names = [f'exog_{i}' for i in range(60)]

    _, _, _, exog_html, _ = forecaster._preprocess_repr(
        exog_names_in_=exog_names,
        as_html=True,
    )

    assert '<em style="color: #999;">\u2026</em>' in exog_html
    assert '...' not in exog_html
    assert 'exog_0' in exog_html
    assert 'exog_59' in exog_html


def test_preprocess_repr_as_html_escapes_special_characters():
    """
    Test _preprocess_repr with as_html=True escapes the special characters of
    HTML in every value returned, and leaves them as they are otherwise.
    """
    name = "<b>a & b</b>"
    forecaster = ForecasterRecursiveMultiSeries(
        LinearRegression(), lags=2
    )
    kwargs = {
        'estimator': LinearRegression(),
        'training_range_': {name: pd.Index(['2000-01-01', '2000-10-01'])},
        'series_names_in_': [name, 'series_2'],
        'exog_names_in_': [name, 'exog_2'],
        'transformer_series': {name: StandardScaler()},
    }

    results = forecaster._preprocess_repr(**kwargs, as_html=True)
    expected = [
        "&#x27;&lt;b&gt;a &amp; b&lt;/b&gt;&#x27;: "
        "[&#x27;2000-01-01&#x27;, &#x27;2000-10-01&#x27;]",
        "&lt;b&gt;a &amp; b&lt;/b&gt;, series_2",
        "&lt;b&gt;a &amp; b&lt;/b&gt;, exog_2",
        "&#x27;&lt;b&gt;a &amp; b&lt;/b&gt;&#x27;: StandardScaler()",
    ]

    assert results[0].startswith("{&#x27;copy_X&#x27;: True")
    for r, e in zip(results[1:], expected):
        assert r == e

    results = forecaster._preprocess_repr(**kwargs)
    expected = [
        "'<b>a & b</b>': ['2000-01-01', '2000-10-01']",
        "<b>a & b</b>, series_2",
        "<b>a & b</b>, exog_2",
        "'<b>a & b</b>': StandardScaler()",
    ]

    assert results[0].startswith("{'copy_X': True")
    for r, e in zip(results[1:], expected):
        assert r == e
