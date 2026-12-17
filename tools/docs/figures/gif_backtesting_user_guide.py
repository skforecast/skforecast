"""
GIFs of the backtesting strategies.

Generates the animations `docs/img/time-series-backtesting-forecasting-*.gif` with
`skforecast.plot.backtesting_gif_creator`. They are used in:

- `docs/introduction-forecasting/introduction-forecasting.md`
- `docs/user_guides/backtesting.ipynb`
- `docs/user_guides/foundation-forecasting-models.ipynb` (only the `foundation` one)

Each GIF is 1080 x 480 pixels (figure of 9 x 4 inches at 120 dpi), sharp at the
650 pixels the pages show it with on high density screens. After creating it,
the script saves it again with a single palette of 64 colors shared by all its
frames, which makes the file about 60 % smaller with no visible change.

Usage (a few seconds per GIF):

    python tools/docs/figures/gif_backtesting_user_guide.py
    python tools/docs/figures/gif_backtesting_user_guide.py --only with-gap fold-stride

The pages declare the size of the images (`width="1080" height="480"`): update
them if `FIGSIZE` or `DPI` change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageSequence  # noqa: E402

from skforecast.datasets import fetch_dataset  # noqa: E402
from skforecast.model_selection import TimeSeriesFold  # noqa: E402
from skforecast.plot import backtesting_gif_creator  # noqa: E402

IMG_DIR = Path(__file__).resolve().parents[3] / "docs" / "img"
PREFIX = "time-series-backtesting-forecasting-"

STEPS = 10
INITIAL_TRAIN_SIZE = 96
WINDOW_SIZE = 12
FIGSIZE = (9, 4)
DPI = 120
FPS = 2
N_COLORS = 64

# name of the file: (arguments of TimeSeriesFold, title of each frame)
GIFS = {
    "no-refit": (
        {"refit": False},
        "Backtesting no refit — Fold {fold_num}",
    ),
    "with-refit": (
        {"refit": True, "fixed_train_size": False},
        "Backtesting with refit — Fold {fold_num} (refit: {refit})",
    ),
    "refit-fixed-train-size": (
        {"refit": True, "fixed_train_size": True},
        "Backtesting with refit and fixed train size — Fold {fold_num} "
        "(refit: {refit})",
    ),
    "intermittent-refit": (
        {"refit": 4, "fixed_train_size": False},
        "Backtesting with intermittent refit — Fold {fold_num} (refit: {refit})",
    ),
    "with-gap": (
        {"refit": True, "fixed_train_size": False, "gap": 5},
        "Backtesting with refit and gap — Fold {fold_num} (refit: {refit})",
    ),
    "fold-stride": (
        {"refit": True, "fixed_train_size": False, "fold_stride": STEPS // 2},
        "Backtesting with fold stride — Fold {fold_num} (refit: {refit})",
    ),
    "foundation": (
        {"refit": True, "fixed_train_size": False},
        "Backtesting with expanding context — Fold {fold_num}",
    ),
}


def load_data() -> pd.Series:
    """
    Load the monthly series `h2o` of `skforecast.datasets`.

    Returns
    -------
    y : pandas Series
        Monthly series with a DatetimeIndex.

    """

    data = fetch_dataset(
        name="h2o",
        raw=True,
        kwargs_read={"names": ["y", "datetime"], "header": 0},
        verbose=False,
    )
    data["datetime"] = pd.to_datetime(data["datetime"], format="%Y-%m-%d")
    data = data.set_index("datetime").asfreq("MS").sort_index()

    return data["y"]


def optimize_gif(path: Path, n_colors: int = N_COLORS) -> None:
    """
    Save a GIF again with a single palette shared by all its frames.

    Matplotlib writes every frame with its own palette of 256 colors. With one
    palette for the whole animation, and without dithering, consecutive frames
    only differ where the plot changes and the file is much smaller.

    Parameters
    ----------
    path : pathlib Path
        GIF file, overwritten in place.
    n_colors : int, default N_COLORS
        Number of colors of the shared palette.

    Returns
    -------
    None

    """

    with Image.open(path) as gif:
        frames = []
        durations = []
        for frame in ImageSequence.Iterator(gif):
            # Matplotlib's own palette leaves the white background slightly gray:
            # it must be pure white, as the page behind the image
            pixels = np.asarray(frame.convert("RGB")).copy()
            pixels[(pixels >= 250).all(axis=2)] = 255
            frames.append(Image.fromarray(pixels))
            durations.append(frame.info.get("duration", 1000 // FPS))

    width, height = frames[0].size
    mosaic = Image.new("RGB", (width, height * len(frames)))
    for i, frame in enumerate(frames):
        mosaic.paste(frame, (0, i * height))
    palette = mosaic.quantize(
        colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )


def main() -> None:
    """
    Create the GIFs in `docs/img/` and print their size.
    """

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument(
        "--only",
        nargs="+",
        default=list(GIFS),
        choices=list(GIFS),
        help="GIFs to create (default all).",
    )
    args = parser.parse_args()

    y = load_data()
    for name in args.only:
        cv_kwargs, title_template = GIFS[name]
        cv = TimeSeriesFold(
            steps=STEPS,
            initial_train_size=INITIAL_TRAIN_SIZE,
            window_size=WINDOW_SIZE,
            allow_incomplete_fold=True,
            verbose=False,
            **cv_kwargs,
        )
        path = IMG_DIR / f"{PREFIX}{name}.gif"
        plt.rcdefaults()
        plt.style.use("default")
        # Without it, Matplotlib leaves about 10 % of the width empty at each side,
        # a white band around the plot in the dark theme of the documentation
        plt.rcParams["figure.constrained_layout.use"] = True
        backtesting_gif_creator(
            data=y,
            cv=cv,
            plot_last_window=False,
            filename=str(path),
            figsize=FIGSIZE,
            plt_style="ggplot",
            title_template=title_template,
            fps=FPS,
            dpi=DPI,
        )
        size_before = path.stat().st_size
        optimize_gif(path)
        with Image.open(path) as gif:
            print(
                f"{path.name}: {gif.size[0]} x {gif.size[1]}, {gif.n_frames} frames, "
                f"{size_before // 1024} KB -> {path.stat().st_size // 1024} KB"
            )


if __name__ == "__main__":
    main()
