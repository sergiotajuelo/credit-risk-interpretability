import logging
from pathlib import Path

import numpy as np
import pandas as pd
from mapie.classification import MapieClassifier

from src.config import CALIBRATION_TABLES_DIR, CONFORMAL_ALPHA, MODEL_DISPLAY_NAMES
from src.data import DataSplit
from src.models import TrainedModel, limit_torch_threads
from src.reporting import CSV_FLOAT_FORMAT, save_table

logger = logging.getLogger(__name__)


class ConformalAnalysis:
    """Split conformal prediction sets: scores from the calibration set, measured on test."""

    def __init__(
        self,
        models: list[TrainedModel],
        split: DataSplit,
        tables_dir: Path = CALIBRATION_TABLES_DIR,
    ) -> None:
        self.models = models
        self.X_cal = split.X_cal
        self.y_cal = split.y_cal
        self.X_test = split.X_test
        self.y_test = split.y_test.to_numpy()
        self.tables_dir = tables_dir

    def run(self) -> pd.DataFrame:
        limit_torch_threads()
        table = pd.DataFrame([self._evaluate(model) for model in self.models])
        for row in table.itertuples():
            logger.info(
                "  %-20s coverage %.1f%%, mean set size %.3f, single-class sets %.1f%%",
                row.modelo,
                row.cobertura_pct,
                row.tamano_medio,
                row.una_clase_pct,
            )
        save_table(table, self.tables_dir / "tabla_conforme.csv", CSV_FLOAT_FORMAT)
        return table

    def prediction_sets(self, model: TrainedModel) -> np.ndarray:
        """Boolean matrix: one row per test application, columns Good and Bad."""
        conformal = MapieClassifier(model.estimator, method="lac", cv="prefit")
        conformal.fit(self.X_cal, self.y_cal)
        _, sets = conformal.predict(self.X_test, alpha=CONFORMAL_ALPHA)
        return sets[:, :, 0]

    def _evaluate(self, model: TrainedModel) -> dict[str, str | float]:
        sets = self.prediction_sets(model)
        sizes = sets.sum(axis=1)
        covered = sets[np.arange(len(sets)), self.y_test]
        return {
            "modelo": MODEL_DISPLAY_NAMES[model.name],
            "cobertura_objetivo_pct": 100 * (1 - CONFORMAL_ALPHA),
            "cobertura_pct": 100 * covered.mean(),
            "tamano_medio": sizes.mean(),
            "una_clase_pct": 100 * (sizes == 1).mean(),
            "dos_clases_pct": 100 * (sizes == 2).mean(),
            "vacios_pct": 100 * (sizes == 0).mean(),
        }
