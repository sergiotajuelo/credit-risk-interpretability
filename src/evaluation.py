import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, log_loss, roc_auc_score

from src.config import (
    CI_PERCENTILES,
    DECISION_THRESHOLD,
    ECE_N_BINS,
    EVALUATION_FIGURES_DIR,
    EVALUATION_TABLES_DIR,
    MAIN_MODELS,
    MODEL_DISPLAY_NAMES,
    N_BOOTSTRAP,
    REFERENCE_MODEL,
    SEED,
)
from src.data import DataSplit
from src.models import TrainedModel
from src.reporting import (
    BLUE,
    CSV_FLOAT_FORMAT,
    DARK_GRAY,
    FIGURE_WIDTH,
    THESIS_STYLE,
    comma_formatter,
    format_interval,
    save_figure,
    save_table,
    spanish_number,
)

METRICS = ["AUC", "Gini", "F1", "Brier", "Log-loss", "ECE"]
GRID_SHAPE = (2, 2)
HISTOGRAM_HEIGHT_RATIO = 0.3

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    metrics: pd.DataFrame
    differences: pd.DataFrame


def calibration_bins(
    y_true: np.ndarray, proba: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per equal-width bin of [0, 1]: number of cases, sum of predicted probabilities and
    number of observed defaults."""
    inner_edges = np.linspace(0, 1, ECE_N_BINS + 1)[1:-1]
    bins = np.digitize(proba, inner_edges)
    counts = np.bincount(bins, minlength=ECE_N_BINS)
    predicted = np.bincount(bins, weights=proba, minlength=ECE_N_BINS)
    observed = np.bincount(bins, weights=y_true, minlength=ECE_N_BINS)
    return counts, predicted, observed


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray) -> float:
    # (n_bin / n) * |observed rate - mean predicted| simplifies to |observed - predicted| / n
    # with the per-bin sums, so empty bins add nothing.
    _, predicted, observed = calibration_bins(y_true, proba)
    return float(np.abs(observed - predicted).sum() / len(y_true))


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    auc = roc_auc_score(y_true, proba)
    return {
        "AUC": auc,
        "Gini": 2 * auc - 1,
        "F1": f1_score(y_true, (proba >= DECISION_THRESHOLD).astype(int)),
        "Brier": brier_score_loss(y_true, proba),
        "Log-loss": log_loss(y_true, proba, labels=[0, 1]),
        "ECE": expected_calibration_error(y_true, proba),
    }


def bootstrap_indices(n: int) -> np.ndarray:
    """Row positions of every resample. They depend only on n and the seed, so every analysis
    of the test set uses the same resamples."""
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOTSTRAP, n))


def significance_label(lower: float, upper: float) -> str:
    return "Sí" if lower > 0 or upper < 0 else "No"


class ModelEvaluator:
    """Evaluates the frozen models on the test set only, with paired bootstrap confidence
    intervals. The positive class is Bad (y = 1)."""

    def __init__(
        self,
        models: list[TrainedModel],
        split: DataSplit,
        figures_dir: Path = EVALUATION_FIGURES_DIR,
        tables_dir: Path = EVALUATION_TABLES_DIR,
    ) -> None:
        self.y_test = split.y_test.to_numpy()
        self.probabilities = {
            model.name: model.default_probability(split.X_test) for model in models
        }
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir

    def run(self) -> EvaluationResult:
        logger.info(
            "Evaluating %d models on %d test rows (default rate %.1f%%)",
            len(self.probabilities),
            len(self.y_test),
            100 * self.y_test.mean(),
        )
        point = pd.DataFrame(
            {
                name: compute_metrics(self.y_test, proba)
                for name, proba in self.probabilities.items()
            }
        ).T[METRICS]
        samples = self._bootstrap()
        result = EvaluationResult(
            metrics=self._metrics_table(point, samples),
            differences=self._differences_table(point, samples),
        )
        save_table(result.metrics, self.tables_dir / "tabla_metricas_o1.csv", CSV_FLOAT_FORMAT)
        save_table(
            self._formatted_table(result.metrics),
            self.tables_dir / "tabla_metricas_o1_formateada.csv",
            CSV_FLOAT_FORMAT,
        )
        save_table(
            result.differences, self.tables_dir / "tabla_diferencias_xgboost.csv", CSV_FLOAT_FORMAT
        )
        self.plot_reliability_diagrams(point["ECE"])
        return result

    def _bootstrap(self) -> dict[str, pd.DataFrame]:
        """Metrics of every model on the same resampled test sets, which makes the
        comparison between models paired."""
        n = len(self.y_test)
        indices = bootstrap_indices(n)
        logger.info("Paired bootstrap: %d resamples of %d rows (seed %d)", N_BOOTSTRAP, n, SEED)
        return {
            name: pd.DataFrame([compute_metrics(self.y_test[idx], proba[idx]) for idx in indices])[
                METRICS
            ]
            for name, proba in self.probabilities.items()
        }

    def _metrics_table(self, point: pd.DataFrame, samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows = []
        for name in self.probabilities:
            lower, upper = np.percentile(samples[name], CI_PERCENTILES, axis=0)
            for i, metric in enumerate(METRICS):
                rows.append(
                    {
                        "modelo": MODEL_DISPLAY_NAMES[name],
                        "metrica": metric,
                        "valor": point.loc[name, metric],
                        "ic_inf": lower[i],
                        "ic_sup": upper[i],
                    }
                )
        table = pd.DataFrame(rows)
        for name in self.probabilities:
            logger.info(
                "  %-20s %s",
                MODEL_DISPLAY_NAMES[name],
                "  ".join(f"{metric} {point.loc[name, metric]:.4f}" for metric in METRICS),
            )
        return table

    def _differences_table(
        self, point: pd.DataFrame, samples: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        rows = []
        for name in self.probabilities:
            if name == REFERENCE_MODEL:
                continue
            differences = samples[name] - samples[REFERENCE_MODEL]
            lower, upper = np.percentile(differences, CI_PERCENTILES, axis=0)
            for i, metric in enumerate(METRICS):
                rows.append(
                    {
                        "modelo": MODEL_DISPLAY_NAMES[name],
                        "metrica": metric,
                        "diferencia": point.loc[name, metric] - point.loc[REFERENCE_MODEL, metric],
                        "ic_inf": lower[i],
                        "ic_sup": upper[i],
                        "significativa": significance_label(lower[i], upper[i]),
                    }
                )
        table = pd.DataFrame(rows)
        significant = table[table["significativa"] == "Sí"]
        logger.info(
            "Differences from %s: %d of %d are significant",
            MODEL_DISPLAY_NAMES[REFERENCE_MODEL],
            len(significant),
            len(table),
        )
        for row in significant.itertuples():
            logger.info(
                "  %s, %s: %+.4f [%+.4f; %+.4f]",
                row.modelo,
                row.metrica,
                row.diferencia,
                row.ic_inf,
                row.ic_sup,
            )
        return table

    def _formatted_table(self, metrics: pd.DataFrame) -> pd.DataFrame:
        text = metrics.apply(
            lambda row: format_interval(row["valor"], row["ic_inf"], row["ic_sup"]), axis=1
        )
        wide = metrics.assign(texto=text).pivot(index="modelo", columns="metrica", values="texto")
        order = [MODEL_DISPLAY_NAMES[name] for name in self.probabilities]
        return (
            wide.loc[order, METRICS].rename_axis("Modelo").rename_axis(None, axis=1).reset_index()
        )

    def plot_reliability_diagrams(self, ece: pd.Series) -> Path:
        n_rows, n_cols = GRID_SHAPE
        bin_width = 1 / ECE_N_BINS
        centers = np.arange(ECE_N_BINS) * bin_width + bin_width / 2
        with plt.rc_context(THESIS_STYLE):
            fig = plt.figure(figsize=(FIGURE_WIDTH, 1.3 * FIGURE_WIDTH), layout="constrained")
            outer = fig.add_gridspec(n_rows, n_cols)
            for i, (cell, name) in enumerate(zip(outer, MAIN_MODELS, strict=True)):
                counts, predicted, observed = calibration_bins(
                    self.y_test, self.probabilities[name]
                )
                filled = counts > 0
                inner = cell.subgridspec(2, 1, height_ratios=[1, HISTOGRAM_HEIGHT_RATIO])
                ax = fig.add_subplot(inner[0])
                ax_hist = fig.add_subplot(inner[1], sharex=ax)

                (diagonal,) = ax.plot([0, 1], [0, 1], color=DARK_GRAY, linestyle="--", linewidth=1)
                (curve,) = ax.plot(
                    predicted[filled] / counts[filled],
                    observed[filled] / counts[filled],
                    color=BLUE,
                    marker="o",
                    markersize=4,
                )
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_title(f"{MODEL_DISPLAY_NAMES[name]} (ECE = {spanish_number(ece[name])})")
                ax.yaxis.set_major_formatter(comma_formatter())
                ax.tick_params(labelbottom=False)
                ax.grid()

                ax_hist.bar(centers, counts, width=bin_width, color=BLUE, edgecolor="white")
                ax_hist.xaxis.set_major_formatter(comma_formatter())
                if i % n_cols == 0:
                    ax.set_ylabel("Proporción observada de impagos")
                    ax_hist.set_ylabel("Solicitudes")
                if i >= n_cols:
                    ax_hist.set_xlabel("Probabilidad predicha de impago")
            fig.legend(
                [curve, diagonal],
                ["Modelo", "Calibración perfecta"],
                loc="outside upper center",
                ncols=2,
                frameon=False,
            )
        return save_figure(fig, self.figures_dir / "fig_diagramas_fiabilidad.png")
