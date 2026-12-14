import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import PARTITION_FIGURES_DIR, PARTITION_TABLES_DIR
from src.data import DataSplit
from src.reporting import (
    BLUE,
    FIGURE_WIDTH,
    ORANGE,
    THESIS_STYLE,
    save_figure,
    save_table,
    spanish_percentage,
)

logger = logging.getLogger(__name__)


class PartitionSummary:
    """Size and class balance of the training, calibration and test sets."""

    def __init__(
        self,
        split: DataSplit,
        figures_dir: Path = PARTITION_FIGURES_DIR,
        tables_dir: Path = PARTITION_TABLES_DIR,
    ) -> None:
        self.targets = {
            "Entrenamiento": split.y_train,
            "Calibración": split.y_cal,
            "Prueba": split.y_test,
        }
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir

    def run(self) -> pd.DataFrame:
        total = sum(len(y) for y in self.targets.values())
        table = pd.DataFrame(
            [
                {
                    "conjunto": name,
                    "n_solicitudes": len(y),
                    "porcentaje": round(100 * len(y) / total, 2),
                    "n_good": int((y == 0).sum()),
                    "n_bad": int(y.sum()),
                    "porcentaje_bad": round(100 * y.mean(), 2),
                }
                for name, y in self.targets.items()
            ]
        )
        save_table(table, self.tables_dir / "tabla_particion.csv")
        self.plot(table)
        return table

    def plot(self, table: pd.DataFrame) -> Path:
        with plt.rc_context(THESIS_STYLE):
            fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.1), layout="constrained")
            segments = [
                ("Good", table["n_good"], 0, BLUE),
                ("Bad", table["n_bad"], table["n_good"], ORANGE),
            ]
            for label, widths, left, color in segments:
                bars = ax.barh(
                    table["conjunto"],
                    widths,
                    left=left,
                    color=color,
                    edgecolor="white",
                    label=label,
                )
                ax.bar_label(bars, label_type="center", color="black")
            total = table["n_solicitudes"].sum()
            for i, row in enumerate(table.itertuples()):
                ax.annotate(
                    f"{row.n_solicitudes} ({spanish_percentage(row.n_solicitudes / total)})\n"
                    f"{spanish_percentage(row.n_bad / row.n_solicitudes)} Bad",
                    (row.n_solicitudes, i),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                )
            ax.invert_yaxis()
            ax.set_xlim(0, 1.2 * table["n_solicitudes"].max())
            ax.grid(axis="x")
            ax.set_xlabel("Número de solicitudes")
            fig.legend(loc="outside upper center", ncols=2, frameon=False)
        return save_figure(fig, self.figures_dir / "fig_particion.png")
