import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.config import FIGURE_DPI, FIGURE_WIDTH_CM, PROJECT_ROOT

CM_PER_INCH = 2.54
FIGURE_WIDTH = FIGURE_WIDTH_CM / CM_PER_INCH
# Figures are drawn at the width they have in the thesis, so these are the printed font sizes.
THESIS_STYLE = {
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#E7E7E7",
    "grid.linewidth": 0.6,
}
BLUE = "#4C72B0"
ORANGE = "#DD8452"
TEAL = "#2A9D8F"
DARK_GRAY = "#333333"

CSV_FLOAT_FORMAT = "%.6f"

logger = logging.getLogger(__name__)


def spanish_number(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def spanish_percentage(fraction: float, decimals: int = 1) -> str:
    return f"{spanish_number(100 * fraction, decimals)} %"


def format_interval(value: float, lower: float, upper: float, decimals: int = 3) -> str:
    numbers = [spanish_number(number, decimals) for number in (value, lower, upper)]
    return "{} [{}; {}]".format(*numbers)


def comma_formatter(decimals: int = 1) -> FuncFormatter:
    return FuncFormatter(lambda value, _: spanish_number(value, decimals))


def save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    logger.info("Saved %s", path.relative_to(PROJECT_ROOT))
    return path


def save_table(table: pd.DataFrame, path: Path, float_format: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format=float_format)
    logger.info("Saved %s", path.relative_to(PROJECT_ROOT))
    return path
