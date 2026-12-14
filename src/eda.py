import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from scipy.stats import spearmanr

from src.config import (
    EDA_CORRELATION_LABEL_THRESHOLD,
    EDA_FIGURES_DIR,
    EDA_HIGH_CORRELATION_THRESHOLD,
    EDA_MAX_DISTINCT_FOR_VALUE_BINS,
    EDA_MONOTONICITY_RHO_THRESHOLD,
    EDA_N_QUANTILE_BINS,
    EDA_TABLES_DIR,
    EXPECTED_DIRECTION,
    FEATURES,
)
from src.preprocessing import invalid_values
from src.reporting import (
    BLUE,
    DARK_GRAY,
    FIGURE_WIDTH,
    ORANGE,
    THESIS_STYLE,
    comma_formatter,
    save_figure,
    save_table,
    spanish_number,
)

DIRECTION_LABELS = {
    "increasing": "creciente",
    "decreasing": "decreciente",
    "none": "sin restricción",
}
UNCLEAR_DIRECTION = "no clara"
CLASS_LABELS = {0: "Good", 1: "Bad"}
DISTRIBUTION_GRID = (4, 3)
DISTRIBUTION_ROW_HEIGHT = 2

logger = logging.getLogger(__name__)


class ExploratoryAnalysis:
    """Descriptive EDA on the raw (not encoded) data. Special codes are treated as missing in
    the figures and summarised separately in a table."""

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        figures_dir: Path = EDA_FIGURES_DIR,
        tables_dir: Path = EDA_TABLES_DIR,
    ) -> None:
        self.X = X
        self.y = y
        self.X_valid = pd.DataFrame(
            {feature: X[feature].mask(X[feature].isin(invalid_values(feature))) for feature in X}
        )
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir

    def class_counts_by_bin(self, feature: str) -> pd.DataFrame:
        """One row per bin with the number of Good (column 0) and Bad (column 1) cases."""
        values = self.X_valid[feature].dropna()
        if values.nunique() <= EDA_MAX_DISTINCT_FOR_VALUE_BINS:
            bins = values.astype(int)
        else:
            bins = pd.qcut(values, EDA_N_QUANTILE_BINS, duplicates="drop")
        return pd.crosstab(bins, self.y.loc[values.index]).sort_index()

    def default_rate_by_bin(self, feature: str) -> pd.Series:
        counts = self.class_counts_by_bin(feature)
        return counts[1] / counts.sum(axis=1)

    def target_table(self) -> pd.DataFrame:
        counts = self.y.value_counts().sort_index()
        table = pd.DataFrame(
            {
                "clase": [CLASS_LABELS[value] for value in counts.index],
                "n_solicitudes": counts.to_numpy(),
                "porcentaje": (100 * counts / len(self.y)).round(2).to_numpy(),
            }
        )
        save_table(table, self.tables_dir / "tabla_clases_objetivo.csv")
        return table

    def class_distribution_table(self) -> pd.DataFrame:
        rows = []
        for feature in FEATURES:
            counts = self.class_counts_by_bin(feature)
            for bin_value, good, bad in zip(counts.index, counts[0], counts[1], strict=True):
                rows.append(
                    {
                        "variable": feature,
                        "tramo": _bin_label(bin_value),
                        "n_good": good,
                        "n_bad": bad,
                        "tasa_impago": round(bad / (good + bad), 4),
                    }
                )
        table = pd.DataFrame(rows)
        save_table(table, self.tables_dir / "tabla_distribucion_por_clase.csv")
        return table

    def plot_class_distribution(self) -> list[Path]:
        """Two images of 12 and 11 features: with the 23 in one, the text would not be legible
        at the width of the thesis page."""
        per_figure = DISTRIBUTION_GRID[0] * DISTRIBUTION_GRID[1]
        return [
            self._plot_class_distribution_part(FEATURES[start : start + per_figure], part)
            for part, start in enumerate(range(0, len(FEATURES), per_figure), start=1)
        ]

    def _plot_class_distribution_part(self, features: list[str], part: int) -> Path:
        n_rows, n_cols = DISTRIBUTION_GRID
        with plt.rc_context(THESIS_STYLE):
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(FIGURE_WIDTH, DISTRIBUTION_ROW_HEIGHT * n_rows),
                layout="constrained",
            )
            for i, ax in enumerate(axes.flat):
                if i >= len(features):
                    ax.set_visible(False)
                    continue
                handles = self._draw_class_distribution(ax, features[i])
                if i % n_cols == 0:
                    ax.set_ylabel("Solicitudes")
            fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
        return save_figure(fig, self.figures_dir / f"fig_distribucion_por_clase_{part}.png")

    def _draw_class_distribution(self, ax: plt.Axes, feature: str) -> list[Artist]:
        counts = self.class_counts_by_bin(feature)
        positions = np.arange(len(counts))
        bars = [
            ax.bar(
                positions + offset,
                counts[value],
                width=0.38,
                color=color,
                label=CLASS_LABELS[value],
            )
            for value, offset, color in ((0, -0.2, BLUE), (1, 0.2, ORANGE))
        ]
        ax.set_xticks(positions)
        ax.set_xticklabels([_bin_label(b) for b in counts.index], rotation=60, ha="right")
        ax.set_title(feature)
        # Headroom so that the rate line runs above most of the bars.
        ax.set_ylim(0, 1.15 * counts.to_numpy().max())
        rate_ax = ax.twinx()
        (line,) = rate_ax.plot(
            positions,
            100 * counts[1] / counts.sum(axis=1),
            color=DARK_GRAY,
            linewidth=1.2,
            marker="o",
            markersize=2.5,
            label="Tasa de impago (%, eje derecho)",
        )
        rate_ax.set_ylim(0, 100)
        rate_ax.set_yticks([0, 50, 100])
        rate_ax.spines["right"].set_visible(True)
        return [*bars, line]

    def plot_target_correlation(self) -> Path:
        table = self.target_correlation_table()
        with plt.rc_context(THESIS_STYLE):
            fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.6), layout="constrained")
            rho = table["rho_spearman"]
            ax.barh(table["variable"], rho, color=np.where(rho > 0, ORANGE, BLUE), height=0.7)
            for i, value in enumerate(rho):
                ax.annotate(
                    spanish_number(value, 2),
                    (value, i),
                    xytext=(3 if value > 0 else -3, 0),
                    textcoords="offset points",
                    ha="left" if value > 0 else "right",
                    va="center",
                    fontsize=7,
                )
            ax.axvline(0, color=DARK_GRAY, linewidth=0.8)
            ax.invert_yaxis()
            ax.margins(x=0.12, y=0.01)
            ax.xaxis.set_major_formatter(comma_formatter())
            ax.grid(axis="x")
            ax.set_xlabel("Correlación de Spearman con el impago (Bad = 1)")
        return save_figure(fig, self.figures_dir / "fig_correlacion_objetivo.png")

    def target_correlation_table(self) -> pd.DataFrame:
        rows = []
        for feature in FEATURES:
            values = self.X_valid[feature].dropna()
            rho = spearmanr(values, self.y.loc[values.index]).correlation
            rows.append({"variable": feature, "n_validos": len(values), "rho_spearman": rho})
        table = pd.DataFrame(rows).sort_values("rho_spearman", ignore_index=True)
        save_table(table.round(4), self.tables_dir / "tabla_correlacion_objetivo.csv")
        return table

    def _monotonicity(self) -> pd.DataFrame:
        rows = []
        for feature in FEATURES:
            rates = self.default_rate_by_bin(feature)
            rho = spearmanr(range(len(rates)), rates.to_numpy()).correlation
            observed = _observed_direction(rho)
            expected = DIRECTION_LABELS[EXPECTED_DIRECTION[feature]]
            matches = "" if EXPECTED_DIRECTION[feature] == "none" else observed == expected
            rows.append(
                {
                    "variable": feature,
                    "n_tramos": len(rates),
                    "rho_spearman": round(rho, 3),
                    "direccion_observada": observed,
                    "direccion_esperada": expected,
                    "coincide": matches,
                }
            )
        return pd.DataFrame(rows)

    def monotonicity_table(self) -> pd.DataFrame:
        table = self._monotonicity()
        mismatches = table[table["coincide"].eq(False)]
        logger.info(
            "Monotonicity: %d of %d constrained features match the expected direction",
            int(table["coincide"].eq(True).sum()),
            int(table["coincide"].ne("").sum()),
        )
        for row in mismatches.itertuples():
            logger.warning(
                "  %s: observed %s (rho=%.2f), expected %s",
                row.variable,
                row.direccion_observada,
                row.rho_spearman,
                row.direccion_esperada,
            )
        save_table(table, self.tables_dir / "tabla_monotonia_observada.csv")
        return table

    def robustness_table(self, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
        """Monotonicity on the full dataset next to the same analysis on the training set."""
        columns = ["variable", "n_tramos", "rho_spearman", "direccion_observada"]
        full = self._monotonicity()[[*columns, "direccion_esperada"]]
        train = ExploratoryAnalysis(X_train, y_train)._monotonicity()[columns]
        table = full.merge(train, on="variable", suffixes=("_completo", "_entrenamiento"))
        table["misma_conclusion"] = (
            table["direccion_observada_completo"] == table["direccion_observada_entrenamiento"]
        )
        changed = table.loc[~table["misma_conclusion"], "variable"].tolist()
        logger.info(
            "Robustness: %d of %d features keep their direction when only the training set is used",
            int(table["misma_conclusion"].sum()),
            len(table),
        )
        if changed:
            logger.warning("  The observed direction changes in %s", ", ".join(changed))
        save_table(table, self.tables_dir / "tabla_robustez_monotonia.csv")
        return table

    def plot_correlation(self) -> Path:
        corr = self.X_valid[FEATURES].corr(method="spearman")
        logger.info("Feature pairs with |Spearman rho| > %.1f:", EDA_HIGH_CORRELATION_THRESHOLD)
        for i, first in enumerate(FEATURES):
            for second in FEATURES[i + 1 :]:
                if abs(corr.loc[first, second]) > EDA_HIGH_CORRELATION_THRESHOLD:
                    logger.info("  %s ~ %s: %.2f", first, second, corr.loc[first, second])
        n = len(FEATURES)
        lower = corr.to_numpy(copy=True)
        lower[np.triu_indices(n)] = np.nan
        with plt.rc_context(THESIS_STYLE):
            fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4.6), layout="constrained")
            image = ax.imshow(lower, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(n - 1), labels=range(1, n))
            ax.set_yticks(range(n), labels=[f"{name}  {i}" for i, name in enumerate(FEATURES, 1)])
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            for i, j in zip(*np.tril_indices(n, k=-1), strict=True):
                if abs(lower[i, j]) >= EDA_CORRELATION_LABEL_THRESHOLD:
                    ax.text(
                        j,
                        i,
                        spanish_number(lower[i, j], 2),
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if lower[i, j] > 0.75 else "black",
                    )
            color_ax = ax.inset_axes([0.45, 0.93, 0.5, 0.03])
            colorbar = fig.colorbar(image, cax=color_ax, orientation="horizontal")
            colorbar.set_label("Correlación de Spearman")
            colorbar.ax.xaxis.set_major_formatter(comma_formatter())
        return save_figure(fig, self.figures_dir / "fig_correlacion.png")

    def special_codes_table(self) -> pd.DataFrame:
        rows = []
        for feature in FEATURES:
            for code in invalid_values(feature):
                has_code = self.X[feature] == code
                if not has_code.any():
                    continue
                rate_code = self.y[has_code].mean()
                rate_rest = self.y[~has_code].mean()
                rows.append(
                    {
                        "variable": feature,
                        "codigo": code,
                        "n_casos": int(has_code.sum()),
                        "tasa_impago_codigo": round(rate_code, 4),
                        "tasa_impago_resto": round(rate_rest, 4),
                        "diferencia": round(rate_code - rate_rest, 4),
                    }
                )
        table = pd.DataFrame(rows)
        strongest = table.loc[table["diferencia"].abs().idxmax()]
        logger.info(
            "Special codes: %d (feature, code) pairs; largest effect %s = %d "
            "(default rate %.1f%% vs %.1f%% for the rest)",
            len(table),
            strongest["variable"],
            strongest["codigo"],
            100 * strongest["tasa_impago_codigo"],
            100 * strongest["tasa_impago_resto"],
        )
        save_table(table, self.tables_dir / "tabla_codigos_especiales.csv")
        return table

    def run(self) -> None:
        logger.info(
            "Exploratory analysis on %d rows (overall default rate %.1f%%)",
            len(self.y),
            100 * self.y.mean(),
        )
        self.target_table()
        self.class_distribution_table()
        self.plot_class_distribution()
        self.plot_target_correlation()
        self.monotonicity_table()
        self.plot_correlation()
        self.special_codes_table()


def _bin_label(bin_value: int | pd.Interval) -> str:
    """Interval bins hold integers, so (a, b] is shown as the integer range a+1 to b."""
    if not isinstance(bin_value, pd.Interval):
        return str(bin_value)
    lowest = math.floor(bin_value.left) + 1
    highest = math.floor(bin_value.right)
    return str(highest) if lowest == highest else f"{lowest}–{highest}"


def _observed_direction(rho: float) -> str:
    if rho >= EDA_MONOTONICITY_RHO_THRESHOLD:
        return DIRECTION_LABELS["increasing"]
    if rho <= -EDA_MONOTONICITY_RHO_THRESHOLD:
        return DIRECTION_LABELS["decreasing"]
    return UNCLEAR_DIRECTION
