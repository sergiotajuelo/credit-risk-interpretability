import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from src.config import (
    CACHE_DIR,
    CI_PERCENTILES,
    DECISION_THRESHOLD,
    EVALUATION_TABLES_DIR,
    MODEL_DISPLAY_NAMES,
    PROJECT_ROOT,
    REFERENCE_MODEL,
    THRESHOLD_GRID_MAX,
    THRESHOLD_GRID_MIN,
    THRESHOLD_GRID_STEP,
)
from src.data import DataSplit
from src.evaluation import bootstrap_indices, significance_label
from src.models import TrainedModel, cross_validation_folds, limit_torch_threads
from src.reporting import CSV_FLOAT_FORMAT, format_interval, save_table, spanish_number

logger = logging.getLogger(__name__)


def threshold_grid() -> np.ndarray:
    n_steps = round((THRESHOLD_GRID_MAX - THRESHOLD_GRID_MIN) / THRESHOLD_GRID_STEP)
    return np.linspace(THRESHOLD_GRID_MIN, THRESHOLD_GRID_MAX, n_steps + 1).round(2)


def f1_at(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    return f1_score(y_true, (proba >= threshold).astype(int))


class ThresholdTuner:
    """Chooses each model's decision threshold with out-of-fold predictions on the training
    set and measures the resulting F1 on the test set."""

    def __init__(
        self,
        models: list[TrainedModel],
        split: DataSplit,
        tables_dir: Path = EVALUATION_TABLES_DIR,
        cache_dir: Path = CACHE_DIR,
        refresh_cache: bool = False,
    ) -> None:
        self.models = models
        self.X_train = split.X_train
        self.y_train = split.y_train
        self.y_test = split.y_test.to_numpy()
        self.test_probabilities = {
            model.name: model.default_probability(split.X_test) for model in models
        }
        self.tables_dir = tables_dir
        self.cache_dir = cache_dir
        self.refresh_cache = refresh_cache

    def run(self) -> pd.DataFrame:
        indices = bootstrap_indices(len(self.y_test))
        thresholds = {}
        out_of_fold_f1 = {}
        samples = {}
        for model in self.models:
            threshold, best_f1 = self.choose_threshold(self._out_of_fold_probability(model))
            thresholds[model.name] = threshold
            out_of_fold_f1[model.name] = best_f1
            proba = self.test_probabilities[model.name]
            samples[model.name] = pd.DataFrame(
                {
                    "default": self._bootstrap_f1(proba, DECISION_THRESHOLD, indices),
                    "tuned": self._bootstrap_f1(proba, threshold, indices),
                }
            )
            logger.info(
                "  %-20s threshold %.2f (out-of-fold F1 %.4f)",
                MODEL_DISPLAY_NAMES[model.name],
                threshold,
                best_f1,
            )
        table = self._table(thresholds, out_of_fold_f1, samples)
        save_table(table, self.tables_dir / "tabla_umbrales.csv", CSV_FLOAT_FORMAT)
        save_table(self._formatted_table(table), self.tables_dir / "tabla_umbrales_formateada.csv")
        return table

    def choose_threshold(self, proba: np.ndarray) -> tuple[float, float]:
        """Threshold with the highest F1 on the training set (the lowest one if several tie)."""
        y_train = self.y_train.to_numpy()
        grid = threshold_grid()
        scores = [f1_at(y_train, proba, threshold) for threshold in grid]
        best = int(np.argmax(scores))
        return float(grid[best]), scores[best]

    def _out_of_fold_probability(self, model: TrainedModel) -> np.ndarray:
        path = self.cache_dir / f"out_of_fold_{model.name}.joblib"
        if path.exists() and not self.refresh_cache:
            logger.info("Loaded cached %s", path.relative_to(PROJECT_ROOT))
            return joblib.load(path)
        start = time.perf_counter()
        limit_torch_threads()
        # cross_val_predict fits clones, so the saved model is not modified.
        proba = cross_val_predict(
            model.estimator,
            self.X_train,
            self.y_train,
            cv=cross_validation_folds(),
            method="predict_proba",
        )[:, 1]
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(proba, path)
        logger.info(
            "Saved %s (%.0f s)", path.relative_to(PROJECT_ROOT), time.perf_counter() - start
        )
        return proba

    def _bootstrap_f1(
        self, proba: np.ndarray, threshold: float, indices: np.ndarray
    ) -> list[float]:
        return [f1_at(self.y_test[idx], proba[idx], threshold) for idx in indices]

    def _table(
        self,
        thresholds: dict[str, float],
        out_of_fold_f1: dict[str, float],
        samples: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        point = {
            name: {
                "default": f1_at(self.y_test, proba, DECISION_THRESHOLD),
                "tuned": f1_at(self.y_test, proba, thresholds[name]),
            }
            for name, proba in self.test_probabilities.items()
        }
        reference = samples[REFERENCE_MODEL]["tuned"]
        rows = []
        for name, f1 in point.items():
            row = {
                "modelo": MODEL_DISPLAY_NAMES[name],
                "umbral": thresholds[name],
                "f1_fuera_de_bloque": out_of_fold_f1[name],
            }
            row |= _with_interval("f1_umbral_05", f1["default"], samples[name]["default"])
            row |= _with_interval("f1_umbral_ajustado", f1["tuned"], samples[name]["tuned"])
            gain = _with_interval(
                "ganancia",
                f1["tuned"] - f1["default"],
                samples[name]["tuned"] - samples[name]["default"],
            )
            row |= gain
            row["ganancia_significativa"] = significance_label(
                gain["ganancia_ic_inf"], gain["ganancia_ic_sup"]
            )
            if name != REFERENCE_MODEL:
                difference = _with_interval(
                    "dif_xgboost",
                    f1["tuned"] - point[REFERENCE_MODEL]["tuned"],
                    samples[name]["tuned"] - reference,
                )
                row |= difference
                row["dif_significativa"] = significance_label(
                    difference["dif_xgboost_ic_inf"], difference["dif_xgboost_ic_sup"]
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def _formatted_table(self, table: pd.DataFrame) -> pd.DataFrame:
        def interval(column: str) -> list[str]:
            columns = [column, f"{column}_ic_inf", f"{column}_ic_sup"]
            return [
                "Referencia" if np.isnan(values[0]) else format_interval(*values)
                for values in table[columns].to_numpy()
            ]

        return pd.DataFrame(
            {
                "Modelo": table["modelo"],
                "Umbral ajustado": [spanish_number(value, 2) for value in table["umbral"]],
                "F1 con umbral 0,5": interval("f1_umbral_05"),
                "F1 con umbral ajustado": interval("f1_umbral_ajustado"),
                "Ganancia": interval("ganancia"),
                "Diferencia respecto a XGBoost": interval("dif_xgboost"),
            }
        )


def _with_interval(name: str, value: float, samples: pd.Series) -> dict[str, float]:
    lower, upper = np.percentile(samples, CI_PERCENTILES)
    return {name: value, f"{name}_ic_inf": lower, f"{name}_ic_sup": upper}
