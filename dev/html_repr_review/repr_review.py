"""
Revisión de la representación HTML de los forecasters frente a la de scikit-learn
(FE-html-repr, dev/ROADMAP.md). Escribe en OUT_DIR los HTML que se comparan e
imprime las medidas del detalle (dev/roadmap_detalle/FE-html-repr.md).

Uso: python dev/html_repr_review/repr_review.py OUT_DIR
Las capturas se hacen después con screenshots.js sobre OUT_DIR.

LightGBM, XGBoost y CatBoost son opcionales: si falta alguno, se omite su caso.
"""

import html
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import estimator_html_repr

import skforecast
from skforecast.preprocessing import RollingFeatures
from skforecast.recursive import ForecasterRecursive

warnings.filterwarnings("ignore")
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "html_repr_out")
out_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(123)

print(
    f"skforecast {skforecast.__version__}, scikit-learn {sklearn.__version__}, "
    f"pandas {pd.__version__}, numpy {np.__version__}"
)


def save(name, content):
    (out_dir / f"{name}.html").write_text(content, encoding="utf-8")
    return len(content.encode())


# 1. Vista actual de skforecast frente a sklearn
# ------------------------------------------------------------------------------
idx = pd.date_range("2020-01-01", periods=200, freq="D")
y = pd.Series(rng.random(200), index=idx, name="sales")
exog = pd.DataFrame(
    {
        "temp": rng.random(200),
        "holiday": pd.Categorical(rng.choice(["a", "b"], 200)),
    },
    index=idx,
)
X_sk = rng.random((50, 3))
y_sk = rng.random(50)

print("\n1. Vista actual (bytes del HTML)")
forecaster = ForecasterRecursive(
    estimator=HistGradientBoostingRegressor(max_iter=50, learning_rate=0.05),
    lags=7,
    window_features=RollingFeatures(stats=["mean", "std"], window_sizes=7),
    transformer_y=StandardScaler(),
    categorical_features="auto",
)
print("  skf_unfitted     ", save("skf_unfitted", forecaster._repr_html_()))
forecaster.fit(y=y, exog=exog)
print("  skf_fitted       ", save("skf_fitted", forecaster._repr_html_()))
pipe = make_pipeline(StandardScaler(), Ridge(alpha=0.3)).fit(X_sk, y_sk)
print("  sk_pipe_fitted   ", save("sk_pipe_fitted", estimator_html_repr(pipe)))
hgb = HistGradientBoostingRegressor(max_iter=50, learning_rate=0.05).fit(X_sk, y_sk)
print("  sk_hgb_fitted    ", save("sk_hgb_fitted", estimator_html_repr(hgb)))

# 2. Casos límite: muchos lags y muchas exógenas
# ------------------------------------------------------------------------------
print("\n2. Casos límite (lags=168, 120 exógenas)")
idx_h = pd.date_range("2020-01-01", periods=1000, freq="h")
y_h = pd.Series(rng.random(1000), index=idx_h)
exog_h = pd.DataFrame(
    rng.random((1000, 120)), index=idx_h, columns=[f"exog_{i}" for i in range(120)]
)
forecaster = ForecasterRecursive(estimator=Ridge(), lags=168)
forecaster.fit(y=y_h, exog=exog_h)
content = forecaster._repr_html_()
lags_li = re.search(r"Lags:</strong>(.*?)</li>", content, re.S).group(1)
print("  caracteres del valor de Lags:", len(lags_li.strip()))
print("  features de entrenamiento:", len(forecaster.X_train_features_names_out_))
print("  'lag_168' aparece en el HTML:", "lag_168" in content)


# 3. Prototipo: diagrama de sklearn en la sección del estimador y bloque de
#    features de entrenamiento
# ------------------------------------------------------------------------------
def prototype(forecaster):
    current = forecaster._repr_html_()
    estimator_block = estimator_html_repr(forecaster.estimator)
    features = getattr(forecaster, "X_train_features_names_out_", None) or []
    names = "".join(
        f"<code style='margin-right:6px'>{html.escape(n)}</code>"
        for n in features[:100]
    )
    features_block = (
        f"<details><summary>Training Features ({len(features)})</summary>"
        f"<div style='margin:4px 0 4px 1.5em;line-height:1.8'>{names}</div></details>"
    )
    new = (
        "<details><summary>Estimator</summary>"
        f"<div style='background:white;padding:4px'>{estimator_block}</div></details>"
        + features_block
    )
    proto = re.sub(
        r"<details>\s*<summary>Estimator Parameters</summary>.*?</details>",
        lambda m: new,
        current,
        flags=re.S,
    )
    return current, proto


estimators = {"pipeline": make_pipeline(StandardScaler(), Ridge(alpha=0.3))}
try:
    from lightgbm import LGBMRegressor

    estimators["lgbm"] = LGBMRegressor(n_estimators=50, learning_rate=0.05, verbose=-1)
except ImportError:
    pass
try:
    from xgboost import XGBRegressor

    estimators["xgb"] = XGBRegressor(n_estimators=50)
except ImportError:
    pass
try:
    from catboost import CatBoostRegressor

    estimators["catboost"] = CatBoostRegressor(
        iterations=20, verbose=0, allow_writing_files=False
    )
except ImportError:
    pass

print("\n3. Prototipo (bytes del HTML y tiempo de generarlo)")
idx = pd.date_range("2020-01-01", periods=300, freq="D")
y = pd.Series(rng.random(300), index=idx, name="sales")
exog = pd.DataFrame({"temp": rng.random(300)}, index=idx)
for name, estimator in estimators.items():
    forecaster = ForecasterRecursive(
        estimator=estimator,
        lags=7,
        window_features=RollingFeatures(stats=["mean"], window_sizes=7),
    )
    forecaster.fit(y=y, exog=exog)
    start = time.perf_counter()
    current, proto = prototype(forecaster)
    elapsed = (time.perf_counter() - start) * 1000
    save(f"proto_{name}", proto)
    print(
        f"  {name:9s} actual={len(current.encode()):>6}  "
        f"prototipo={len(proto.encode()):>6}  {elapsed:.1f} ms"
    )

print(f"\nHTML escritos en {out_dir.resolve()}")
