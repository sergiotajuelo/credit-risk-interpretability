import logging
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from src.config import (
    AGREEMENT_TOP_K,
    COHERENCE_FEATURES,
    COHERENCE_RHO_THRESHOLD,
    DECISION_THRESHOLD,
    EXAMPLE_N_FEATURES,
    EXPECTED_DIRECTION,
    EXPLANATION_FIGURES_DIR,
    EXPLANATION_SAMPLE_SIZE,
    EXPLANATION_TABLES_DIR,
    FEATURES,
    FIDELITY_N_RANDOM_DRAWS,
    FIDELITY_TOP_K,
    MODEL_DISPLAY_NAMES,
    ORDINAL_MONOTONE_VALUES,
    SEED,
    STABILITY_N_PERTURBATIONS,
    STABILITY_NOISE_FRACTION,
    STABILITY_SAMPLE_SIZE,
)
from src.data import DataSplit
from src.explanations import (
    METHOD_DISPLAY_NAMES,
    Explanations,
    ExplanationStore,
    ModelExplainer,
    explanation_methods,
    valid_mask,
)
from src.models import TrainedModel
from src.reporting import (
    BLUE,
    CSV_FLOAT_FORMAT,
    DARK_GRAY,
    FIGURE_WIDTH,
    ORANGE,
    TEAL,
    THESIS_STYLE,
    comma_formatter,
    save_figure,
    save_table,
    spanish_number,
    spanish_percentage,
)

METHOD_COLORS = {"shap": BLUE, "lime": ORANGE, "own": TEAL}
PAIR_COLORS = ["#B5B5B5", "#808080", "#4A4A4A"]
INCREASING, DECREASING, UNCLEAR = "creciente", "decreciente", "no clara"

logger = logging.getLogger(__name__)


def top_features(contributions: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k features with the largest absolute contribution, per request."""
    return np.argsort(-np.abs(contributions), axis=1, kind="stable")[:, :k]


def direction(rho: float) -> str:
    if rho >= COHERENCE_RHO_THRESHOLD:
        return INCREASING
    if rho <= -COHERENCE_RHO_THRESHOLD:
        return DECREASING
    return UNCLEAR


class ExplanationQuality:
    """Measures fidelity, stability, agreement and domain coherence of the SHAP, LIME and
    own explanations of the main models on a stratified sample of the test set."""

    def __init__(
        self,
        models: list[TrainedModel],
        split: DataSplit,
        figures_dir: Path = EXPLANATION_FIGURES_DIR,
        tables_dir: Path = EXPLANATION_TABLES_DIR,
        refresh_cache: bool = False,
    ) -> None:
        self.models = models
        self.X_train = split.X_train
        self.X, _, self.y, _ = train_test_split(
            split.X_test,
            split.y_test,
            train_size=EXPLANATION_SAMPLE_SIZE,
            stratify=split.y_test,
            random_state=SEED,
        )
        valid_train = self.X_train.where(valid_mask(self.X_train))
        self.medians = valid_train.median()
        self.stds = valid_train.std()
        self.X_perturbed = self._perturbations()
        self.store = ExplanationStore(refresh=refresh_cache)
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir

    def run(self) -> pd.DataFrame:
        logger.info(
            "Explaining %d test requests (%d with %d perturbations each)",
            len(self.X),
            STABILITY_SAMPLE_SIZE,
            STABILITY_N_PERTURBATIONS,
        )
        explainers = {m.name: ModelExplainer(m, self.X_train) for m in self.models}
        explanations = {
            (name, method): self.store.get(explainer, method, self.X, self.X_perturbed)
            for name, explainer in explainers.items()
            for method in explanation_methods(name)
        }
        table = self._quality_table(explainers, explanations)
        save_table(table, self.tables_dir / "tabla_calidad_explicaciones.csv", CSV_FLOAT_FORMAT)
        save_table(
            self._formatted_quality_table(table),
            self.tables_dir / "tabla_calidad_explicaciones_formateada.csv",
        )
        agreement = self._agreement_table(explanations)
        save_table(agreement, self.tables_dir / "tabla_acuerdo_metodos.csv", CSV_FLOAT_FORMAT)
        save_table(
            self._coherence_detail(explanations),
            self.tables_dir / "tabla_coherencia_detalle.csv",
            CSV_FLOAT_FORMAT,
        )
        save_table(self._times_table(explanations), self.tables_dir / "tabla_tiempos.csv")
        self.plot_summary(table, agreement)
        self.plot_example(explainers, explanations)
        return table

    def _perturbations(self) -> np.ndarray:
        """Gaussian noise on the valid values only; special codes are left untouched."""
        X = self.X.iloc[:STABILITY_SAMPLE_SIZE]
        rng = np.random.default_rng(SEED)
        shape = (len(X), STABILITY_N_PERTURBATIONS, len(FEATURES))
        noise = rng.normal(size=shape) * (STABILITY_NOISE_FRACTION * self.stds.to_numpy())
        valid = valid_mask(X).to_numpy()[:, None, :]
        return X.to_numpy(dtype=float)[:, None, :] + noise * valid

    def fidelity(self, explainer: ModelExplainer, features: np.ndarray, base: np.ndarray) -> float:
        """Mean absolute change in the probability of Bad when the given features of each
        request are set to their training median."""
        X = self.X.to_numpy(dtype=float).copy()
        medians = self.medians.to_numpy()
        rows = np.arange(len(X))[:, None]
        X[rows, features] = medians[features]
        return float(np.mean(np.abs(explainer.probability(X) - base)))

    def random_fidelity(self, explainer: ModelExplainer, k: int, base: np.ndarray) -> float:
        rng = np.random.default_rng(SEED)
        draws = [
            self.fidelity(
                explainer,
                np.vstack([rng.choice(len(FEATURES), k, replace=False) for _ in self.X.index]),
                base,
            )
            for _ in range(FIDELITY_N_RANDOM_DRAWS)
        ]
        return float(np.mean(draws))

    @staticmethod
    def stability(explanations: Explanations) -> float:
        rhos = [
            spearmanr(original, perturbed).correlation
            for original, by_request in zip(
                explanations.original, explanations.perturbed, strict=False
            )
            for perturbed in by_request
        ]
        return float(np.nanmean(rhos))

    def coherence(self, explanations: Explanations) -> pd.DataFrame:
        rows = []
        valid = valid_mask(self.X)
        for feature in COHERENCE_FEATURES:
            keep = valid[feature]
            if feature in ORDINAL_MONOTONE_VALUES:
                keep &= self.X[feature].isin(ORDINAL_MONOTONE_VALUES[feature])
            values = self.X.loc[keep, feature]
            contributions = explanations.original[keep.to_numpy(), FEATURES.index(feature)]
            rho = spearmanr(values, contributions).correlation
            observed = direction(rho)
            expected = INCREASING if EXPECTED_DIRECTION[feature] == "increasing" else DECREASING
            rows.append(
                {
                    "modelo": MODEL_DISPLAY_NAMES[explanations.model],
                    "metodo": METHOD_DISPLAY_NAMES[explanations.method],
                    "variable": feature,
                    "n": int(keep.sum()),
                    "rho_spearman": rho,
                    "direccion_observada": observed,
                    "direccion_esperada": expected,
                    "coincide": observed == expected,
                }
            )
        return pd.DataFrame(rows)

    def _quality_table(
        self,
        explainers: dict[str, ModelExplainer],
        explanations: dict[tuple[str, str], Explanations],
    ) -> pd.DataFrame:
        rows = []
        for name, explainer in explainers.items():
            base = explainer.probability(self.X)
            random = {k: self.random_fidelity(explainer, k, base) for k in FIDELITY_TOP_K}
            for method in explanation_methods(name):
                current = explanations[(name, method)]
                row = {"modelo": MODEL_DISPLAY_NAMES[name], "metodo": METHOD_DISPLAY_NAMES[method]}
                for k in FIDELITY_TOP_K:
                    top = self.fidelity(explainer, top_features(current.original, k), base)
                    row |= {
                        f"fidelidad_k{k}": top,
                        f"fidelidad_azar_k{k}": random[k],
                        f"cociente_k{k}": top / random[k],
                    }
                coherence = self.coherence(current)
                row |= {
                    "estabilidad": self.stability(current),
                    "coherencia_n": int(coherence["coincide"].sum()),
                    "coherencia": coherence["coincide"].mean(),
                }
                rows.append(row)
                logger.info(
                    "  %-20s %-7s ratio k=%d %.2f, stability %.3f, coherence %d/%d",
                    row["modelo"],
                    row["metodo"],
                    FIDELITY_TOP_K[-1],
                    row[f"cociente_k{FIDELITY_TOP_K[-1]}"],
                    row["estabilidad"],
                    row["coherencia_n"],
                    len(COHERENCE_FEATURES),
                )
        return pd.DataFrame(rows)

    def _formatted_quality_table(self, table: pd.DataFrame) -> pd.DataFrame:
        formatted = table[["modelo", "metodo"]].rename(
            columns={"modelo": "Modelo", "metodo": "Método"}
        )
        for k in FIDELITY_TOP_K:
            formatted[f"Fidelidad k = {k} (azar)"] = [
                f"{spanish_number(top)} ({spanish_number(random)})"
                for top, random in table[[f"fidelidad_k{k}", f"fidelidad_azar_k{k}"]].to_numpy()
            ]
            formatted[f"Cociente k = {k}"] = table[f"cociente_k{k}"].map(
                lambda value: spanish_number(value, 2)
            )
        formatted["Estabilidad"] = table["estabilidad"].map(spanish_number)
        formatted["Coherencia"] = [
            f"{int(n)}/{len(COHERENCE_FEATURES)} ({spanish_percentage(fraction)})"
            for n, fraction in table[["coherencia_n", "coherencia"]].to_numpy()
        ]
        return formatted

    def _agreement_table(self, explanations: dict[tuple[str, str], Explanations]) -> pd.DataFrame:
        rows = []
        for model in self.models:
            for first, second in combinations(explanation_methods(model.name), 2):
                a = explanations[(model.name, first)].original
                b = explanations[(model.name, second)].original
                top_a = top_features(a, AGREEMENT_TOP_K)
                top_b = top_features(b, AGREEMENT_TOP_K)
                shared = [np.intersect1d(i, j) for i, j in zip(top_a, top_b, strict=True)]
                signs = [
                    np.mean(np.sign(a[r, common]) == np.sign(b[r, common]))
                    for r, common in enumerate(shared)
                    if len(common)
                ]
                rows.append(
                    {
                        "modelo": MODEL_DISPLAY_NAMES[model.name],
                        "pareja": f"{METHOD_DISPLAY_NAMES[first]}-{METHOD_DISPLAY_NAMES[second]}",
                        "acuerdo_variables": np.mean([len(c) for c in shared]) / AGREEMENT_TOP_K,
                        "acuerdo_signo": np.mean(signs),
                        "n_con_comunes": len(signs),
                    }
                )
        return pd.DataFrame(rows)

    def _coherence_detail(self, explanations: dict[tuple[str, str], Explanations]) -> pd.DataFrame:
        return pd.concat([self.coherence(e) for e in explanations.values()], ignore_index=True)

    @staticmethod
    def _times_table(explanations: dict[tuple[str, str], Explanations]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "modelo": MODEL_DISPLAY_NAMES[e.model],
                    "metodo": METHOD_DISPLAY_NAMES[e.method],
                    "explicaciones": len(e.original) + e.perturbed[..., 0].size,
                    "segundos": round(e.seconds, 1),
                }
                for e in explanations.values()
            ]
        )

    def plot_summary(self, table: pd.DataFrame, agreement: pd.DataFrame) -> Path:
        model_names = [MODEL_DISPLAY_NAMES[m.name] for m in self.models]
        k_low, k_high = FIDELITY_TOP_K
        method_panels = [
            (f"cociente_k{k_low}", f"Fidelidad, k = {k_low} (cociente)", True),
            (f"cociente_k{k_high}", f"Fidelidad, k = {k_high} (cociente)", True),
            ("estabilidad", "Estabilidad (ρ de Spearman)", False),
            ("coherencia", "Coherencia con el dominio (%)", False),
        ]
        pair_panels = [
            ("acuerdo_variables", "Acuerdo en variables (%)"),
            ("acuerdo_signo", "Acuerdo en signo (%)"),
        ]
        with plt.rc_context(THESIS_STYLE):
            fig, axes = plt.subplots(
                3, 2, figsize=(FIGURE_WIDTH, 1.05 * FIGURE_WIDTH), layout="constrained"
            )
            for ax, (column, label, ratio) in zip(axes.flat, method_panels, strict=False):
                values = table.pivot(index="modelo", columns="metodo", values=column)
                if column == "coherencia":
                    values = 100 * values
                labels = [METHOD_DISPLAY_NAMES[m] for m in METHOD_COLORS]
                colors = list(METHOD_COLORS.values())
                _grouped_bars(ax, values.reindex(model_names), labels, colors)
                ax.set_title(label)
                if ratio:
                    ax.axhline(1, color=DARK_GRAY, linewidth=0.8, linestyle="--")
                ax.yaxis.set_major_formatter(comma_formatter(0 if column == "coherencia" else 1))
            pairs = list(dict.fromkeys(agreement["pareja"]))
            for ax, (column, label) in zip(axes[2], pair_panels, strict=True):
                values = 100 * agreement.pivot(index="modelo", columns="pareja", values=column)
                _grouped_bars(ax, values.reindex(model_names), pairs, PAIR_COLORS)
                ax.set_title(label)
                ax.set_ylim(0, 100)
                ax.yaxis.set_major_formatter(comma_formatter(0))
            axes[1, 1].set_ylim(0, 100)
            method_handles = axes[0, 0].get_legend_handles_labels()
            pair_handles = axes[2, 0].get_legend_handles_labels()
            fig.legend(*method_handles, loc="outside upper center", ncols=3, frameon=False)
            fig.legend(*pair_handles, loc="outside lower center", ncols=3, frameon=False)
        return save_figure(fig, self.figures_dir / "fig_calidad_explicaciones.png")

    def example_request(self, explainers: dict[str, ModelExplainer]) -> int:
        """Request denied by every model whose mean probability of Bad is the median of
        those requests."""
        proba = pd.DataFrame(
            {name: e.probability(self.X) for name, e in explainers.items()}, index=self.X.index
        )
        denied = proba[(proba >= DECISION_THRESHOLD).all(axis=1)].mean(axis=1)
        return int((denied - denied.median()).abs().idxmin())

    def plot_example(
        self,
        explainers: dict[str, ModelExplainer],
        explanations: dict[tuple[str, str], Explanations],
    ) -> Path:
        request = self.example_request(explainers)
        position = self.X.index.get_loc(request)
        row = self.X.loc[[request]]
        logger.info("Example request: test index %d, values %s", request, row.iloc[0].to_dict())
        with plt.rc_context(THESIS_STYLE):
            fig, axes = plt.subplots(
                len(explainers),
                1,
                figsize=(FIGURE_WIDTH, 1.25 * FIGURE_WIDTH),
                sharex=True,
                layout="constrained",
            )
            for ax, (name, explainer) in zip(axes, explainers.items(), strict=True):
                contributions = explanations[(name, "shap")].original[position]
                order = top_features(contributions[None, :], EXAMPLE_N_FEATURES)[0][::-1]
                values = contributions[order]
                ax.barh(
                    range(len(order)),
                    values,
                    color=np.where(values > 0, ORANGE, BLUE),
                    height=0.7,
                )
                ax.set_yticks(
                    range(len(order)),
                    [f"{FEATURES[j]} = {row.iloc[0, j]}" for j in order],
                    fontsize=7,
                )
                ax.axvline(0, color=DARK_GRAY, linewidth=0.8)
                p = explainer.probability(row)[0]
                ax.set_title(
                    f"{MODEL_DISPLAY_NAMES[name]} (probabilidad de impago {spanish_number(p, 2)})",
                    loc="left",
                )
                ax.grid(axis="x")
            axes[-1].set_xlabel("Contribución SHAP a la probabilidad de impago")
            axes[-1].xaxis.set_major_locator(MultipleLocator(0.05))
            axes[-1].xaxis.set_major_formatter(comma_formatter(2))
            handles = [
                plt.Rectangle((0, 0), 1, 1, color=ORANGE),
                plt.Rectangle((0, 0), 1, 1, color=BLUE),
            ]
            fig.legend(
                handles,
                ["Aumenta el riesgo", "Reduce el riesgo"],
                loc="outside upper center",
                ncols=2,
                frameon=False,
            )
        return save_figure(fig, self.figures_dir / "fig_explicacion_ejemplo.png")


def _grouped_bars(ax: plt.Axes, values: pd.DataFrame, labels: list[str], colors: list[str]) -> None:
    present = [label for label in labels if label in values.columns]
    width = 0.8 / len(present)
    positions = np.arange(len(values))
    for i, label in enumerate(present):
        color = colors[labels.index(label)]
        offset = (i - (len(present) - 1) / 2) * width
        ax.bar(positions + offset, values[label], width * 0.9, color=color, label=label)
    ax.set_xticks(positions, [name.replace(" ", "\n") for name in values.index], fontsize=7)
    ax.grid(axis="y")
