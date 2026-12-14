import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from venn_abers import VennAbers

from src.config import (
    CALIBRATION_FIGURES_DIR,
    CALIBRATION_TABLES_DIR,
    CI_PERCENTILES,
    MODEL_DISPLAY_NAMES,
    N_BOOTSTRAP,
)
from src.data import DataSplit
from src.evaluation import (
    bootstrap_indices,
    calibration_bins,
    expected_calibration_error,
    significance_label,
)
from src.models import TrainedModel
from src.reporting import (
    BLUE,
    CSV_FLOAT_FORMAT,
    DARK_GRAY,
    FIGURE_WIDTH,
    ORANGE,
    THESIS_STYLE,
    comma_formatter,
    format_interval,
    save_figure,
    save_table,
)

UNCALIBRATED = "Sin calibrar"
VENN_ABERS = "Venn-ABERS"
METRICS = ["ECE", "Log-loss", "Brier"]
GRID_SHAPE = (2, 2)

logger = logging.getLogger(__name__)


def platt_scaling(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    """Logistic regression on the logit of the predicted probability."""
    model = LogisticRegression(penalty=None).fit(_logit(p_cal), y_cal)
    return model.predict_proba(_logit(p_test))[:, 1]


def isotonic_regression(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p_cal, y_cal)
    return model.predict(p_test)


def venn_abers_interval(
    p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probability and [p0, p1] interval of the inductive Venn-ABERS predictor."""
    model = VennAbers().fit(_two_columns(p_cal), y_cal)
    calibrated, interval = model.predict_proba(_two_columns(p_test))
    return calibrated[:, 1], interval


def venn_abers(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    return venn_abers_interval(p_cal, y_cal, p_test)[0]


CALIBRATORS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = {
    "Platt": platt_scaling,
    "Isotónica": isotonic_regression,
    VENN_ABERS: venn_abers,
}


def calibration_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    return {
        "ECE": expected_calibration_error(y_true, proba),
        "Log-loss": log_loss(y_true, proba, labels=[0, 1]),
        "Brier": brier_score_loss(y_true, proba),
    }


class CalibrationAnalysis:
    """Fits the calibrators on the calibration set with the saved models untouched, and
    measures them on the test set."""

    def __init__(
        self,
        models: list[TrainedModel],
        split: DataSplit,
        figures_dir: Path = CALIBRATION_FIGURES_DIR,
        tables_dir: Path = CALIBRATION_TABLES_DIR,
    ) -> None:
        self.y_cal = split.y_cal.to_numpy()
        self.y_test = split.y_test.to_numpy()
        # float64: XGBoost returns float32, whose coarser epsilon changes how log_loss clips.
        self.p_cal = {m.name: m.default_probability(split.X_cal).astype(float) for m in models}
        self.p_test = {m.name: m.default_probability(split.X_test).astype(float) for m in models}
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir

    def run(self) -> pd.DataFrame:
        logger.info(
            "Fitting %d calibrators per model on %d calibration rows",
            len(CALIBRATORS),
            len(self.y_cal),
        )
        probabilities = {name: self._calibrated_probabilities(name) for name in self.p_test}
        table = self._metrics_table(probabilities)
        save_table(table, self.tables_dir / "tabla_calibradores.csv", CSV_FLOAT_FORMAT)
        save_table(
            self._formatted_table(table), self.tables_dir / "tabla_calibradores_formateada.csv"
        )
        save_table(
            self._interval_width_table(),
            self.tables_dir / "tabla_anchura_venn_abers.csv",
            CSV_FLOAT_FORMAT,
        )
        self.plot_reliability(probabilities)
        return table

    def _calibrated_probabilities(self, name: str) -> dict[str, np.ndarray]:
        p_cal, p_test = self.p_cal[name], self.p_test[name]
        calibrated = {
            label: calibrate(p_cal, self.y_cal, p_test) for label, calibrate in CALIBRATORS.items()
        }
        return {UNCALIBRATED: p_test, **calibrated}

    def _metrics_table(self, probabilities: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
        indices = bootstrap_indices(len(self.y_test))
        logger.info("Paired bootstrap of the calibration metrics: %d resamples", N_BOOTSTRAP)
        rows = []
        for name, by_calibrator in probabilities.items():
            samples = {
                label: pd.DataFrame(
                    [calibration_metrics(self.y_test[idx], proba[idx]) for idx in indices]
                )
                for label, proba in by_calibrator.items()
            }
            point = {
                label: calibration_metrics(self.y_test, proba)
                for label, proba in by_calibrator.items()
            }
            for label in by_calibrator:
                for metric in METRICS:
                    lower, upper = np.percentile(samples[label][metric], CI_PERCENTILES)
                    row = {
                        "modelo": MODEL_DISPLAY_NAMES[name],
                        "calibrador": label,
                        "metrica": metric,
                        "valor": point[label][metric],
                        "ic_inf": lower,
                        "ic_sup": upper,
                    }
                    if label != UNCALIBRATED:
                        lower, upper = np.percentile(
                            samples[label][metric] - samples[UNCALIBRATED][metric], CI_PERCENTILES
                        )
                        row |= {
                            "diferencia": point[label][metric] - point[UNCALIBRATED][metric],
                            "dif_ic_inf": lower,
                            "dif_ic_sup": upper,
                            "significativa": significance_label(lower, upper),
                        }
                    rows.append(row)
                logger.info(
                    "  %-20s %-12s %s",
                    MODEL_DISPLAY_NAMES[name],
                    label,
                    "  ".join(f"{metric} {point[label][metric]:.4f}" for metric in METRICS),
                )
        return pd.DataFrame(rows)

    def _formatted_table(self, table: pd.DataFrame) -> pd.DataFrame:
        text = [
            format_interval(*values) for values in table[["valor", "ic_inf", "ic_sup"]].to_numpy()
        ]
        wide = table.assign(texto=text).pivot(
            index=["modelo", "calibrador"], columns="metrica", values="texto"
        )
        order = table[["modelo", "calibrador"]].drop_duplicates()
        return wide.loc[pd.MultiIndex.from_frame(order), METRICS].reset_index()

    def _interval_width_table(self) -> pd.DataFrame:
        rows = []
        for name in self.p_test:
            _, interval = venn_abers_interval(self.p_cal[name], self.y_cal, self.p_test[name])
            width = interval[:, 1] - interval[:, 0]
            rows.append(
                {
                    "modelo": MODEL_DISPLAY_NAMES[name],
                    "anchura_media": width.mean(),
                    "anchura_mediana": np.median(width),
                    "anchura_maxima": width.max(),
                }
            )
        return pd.DataFrame(rows)

    def plot_reliability(self, probabilities: dict[str, dict[str, np.ndarray]]) -> Path:
        n_rows, n_cols = GRID_SHAPE
        curves = [(UNCALIBRATED, BLUE, "o"), (VENN_ABERS, ORANGE, "s")]
        with plt.rc_context(THESIS_STYLE):
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(FIGURE_WIDTH, 1.05 * FIGURE_WIDTH),
                sharex=True,
                sharey=True,
                layout="constrained",
            )
            for ax, (name, by_calibrator) in zip(axes.flat, probabilities.items(), strict=True):
                ax.plot(
                    [0, 1],
                    [0, 1],
                    color=DARK_GRAY,
                    linestyle="--",
                    linewidth=1,
                    label="Calibración perfecta",
                )
                for label, color, marker in curves:
                    counts, predicted, observed = calibration_bins(
                        self.y_test, by_calibrator[label]
                    )
                    filled = counts > 0
                    ax.plot(
                        predicted[filled] / counts[filled],
                        observed[filled] / counts[filled],
                        color=color,
                        marker=marker,
                        markersize=4,
                        clip_on=False,
                        label=label,
                    )
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")
                ax.set_title(MODEL_DISPLAY_NAMES[name])
                ax.xaxis.set_major_formatter(comma_formatter())
                ax.yaxis.set_major_formatter(comma_formatter())
                ax.grid()
            for ax in axes[:, 0]:
                ax.set_ylabel("Proporción observada de impagos")
            for ax in axes[-1]:
                ax.set_xlabel("Probabilidad predicha de impago")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
        return save_figure(fig, self.figures_dir / "fig_fiabilidad_venn_abers.png")


def _logit(proba: np.ndarray) -> np.ndarray:
    return np.log(proba / (1 - proba)).reshape(-1, 1)


def _two_columns(proba: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - proba, proba])
