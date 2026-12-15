import io
import logging
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import dice_ml
import joblib
import numpy as np
import pandas as pd
from raiutils.exceptions import UserConfigValidationException

from src.config import (
    COUNTERFACTUAL_CACHE_DIR,
    COUNTERFACTUAL_SAMPLE_SIZE,
    COUNTERFACTUAL_TABLES_DIR,
    COUNTERFACTUALS_PER_REQUEST,
    DECISION_THRESHOLD,
    DICE_METHOD,
    EXPECTED_DIRECTION,
    FEATURES,
    MODEL_DISPLAY_NAMES,
    MODIFIABLE,
    PROJECT_ROOT,
    SEED,
    TARGET,
)
from src.data import DataSplit
from src.explanations import valid_mask
from src.models import TrainedModel, limit_torch_threads
from src.reporting import CSV_FLOAT_FORMAT, save_table, spanish_number, spanish_percentage

GOOD = 0
RUN_FEATURES = {"free": FEATURES, "restricted": MODIFIABLE}
RUN_DISPLAY_NAMES = {"free": "Libre", "restricted": "Restringida"}
# Sign of the change that lowers the risk, for the features with an expected direction.
RISK_REDUCING_SIGN = {"increasing": -1, "decreasing": 1}
NOT_APPLICABLE = "No aplica"

logger = logging.getLogger(__name__)


@dataclass
class Counterfactuals:
    """DiCE counterfactuals of one model and run, rounded to integers, by test index."""

    model: str
    run: str
    index: list[int]
    examples: dict[int, pd.DataFrame]
    seconds: float


class CounterfactualGenerator:
    """DiCE with the model-agnostic random method on the whole pipeline."""

    def __init__(
        self, model: TrainedModel, split: DataSplit, valid_ranges: dict[str, list[int]]
    ) -> None:
        self.model = model
        self.valid_ranges = valid_ranges
        data = dice_ml.Data(
            dataframe=split.X_train.assign(**{TARGET: split.y_train}),
            continuous_features=FEATURES,
            outcome_name=TARGET,
        )
        backend = dice_ml.Model(model=model.estimator, backend="sklearn")
        self.dice = dice_ml.Dice(data, backend, method=DICE_METHOD)

    def generate(self, row: pd.DataFrame, run: str, seed: int) -> pd.DataFrame:
        features = RUN_FEATURES[run]
        # Only the features that may vary get a range: DiCE rejects a request whose fixed
        # features fall outside their range, which a special code always does.
        permitted_range = {f: self.valid_ranges[f] for f in features}
        limit_torch_threads()
        # DiCE prints a progress bar and a message per request even with verbose=False.
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                result = self.dice.generate_counterfactuals(
                    row,
                    total_CFs=COUNTERFACTUALS_PER_REQUEST,
                    desired_class=GOOD,
                    permitted_range=permitted_range,
                    features_to_vary=features,
                    random_seed=seed,
                    verbose=False,
                )
        except UserConfigValidationException:
            return pd.DataFrame(columns=FEATURES)
        found = result.cf_examples_list[0].final_cfs_df
        if found is None:
            return pd.DataFrame(columns=FEATURES)
        return found[FEATURES].astype(float).round().astype(int).reset_index(drop=True)


class CounterfactualStore:
    """Computes counterfactuals once and keeps them in results/cache/counterfactuals."""

    def __init__(self, cache_dir: Path = COUNTERFACTUAL_CACHE_DIR, refresh: bool = False) -> None:
        self.cache_dir = cache_dir
        self.refresh = refresh

    def get(self, generator: CounterfactualGenerator, run: str, X: pd.DataFrame) -> Counterfactuals:
        name = generator.model.name
        path = self.cache_dir / f"{name}_{run}.joblib"
        index = [int(i) for i in X.index]
        if path.exists() and not self.refresh:
            cached = joblib.load(path)
            if cached.index == index:
                logger.info("Loaded cached counterfactuals %s", path.relative_to(PROJECT_ROOT))
                return cached
        label = f"{RUN_DISPLAY_NAMES[run].lower()} run on {MODEL_DISPLAY_NAMES[name]}"
        logger.info("Computing counterfactuals, %s", label)
        start = time.perf_counter()
        # One seed per request, as in the explanations, so each result is reproducible alone.
        examples = {i: generator.generate(X.loc[[i]], run, SEED + i) for i in index}
        counterfactuals = Counterfactuals(name, run, index, examples, time.perf_counter() - start)
        logger.info("  %s took %.0f s", label, counterfactuals.seconds)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(counterfactuals, path)
        return counterfactuals


class CounterfactualAnalysis:
    """Measures how actionable the DiCE counterfactuals of the main models are, on test
    requests that all four models deny."""

    def __init__(
        self,
        models: list[TrainedModel],
        split: DataSplit,
        tables_dir: Path = COUNTERFACTUAL_TABLES_DIR,
        refresh_cache: bool = False,
    ) -> None:
        self.models = models
        self.split = split
        probabilities = pd.DataFrame(
            {m.name: m.default_probability(split.X_test) for m in models}, index=split.X_test.index
        )
        denied = probabilities.index[(probabilities >= DECISION_THRESHOLD).all(axis=1)]
        self.n_denied = len(denied)
        size = min(COUNTERFACTUAL_SAMPLE_SIZE, self.n_denied)
        if size < COUNTERFACTUAL_SAMPLE_SIZE:
            logger.warning("Only %d test requests are denied by every model", size)
        chosen = pd.Series(denied).sample(size, random_state=SEED)
        self.X = split.X_test.loc[chosen]
        valid_train = split.X_train.where(valid_mask(split.X_train))
        self.valid_ranges = {
            f: [int(valid_train[f].min()), int(valid_train[f].max())] for f in FEATURES
        }
        self.ranges = pd.Series({f: high - low for f, (low, high) in self.valid_ranges.items()})
        self.store = CounterfactualStore(refresh=refresh_cache)
        self.tables_dir = tables_dir

    def run(self) -> pd.DataFrame:
        logger.info(
            "Generating counterfactuals for %d of the %d test requests denied by every model",
            len(self.X),
            self.n_denied,
        )
        results = {}
        for model in self.models:
            generator = CounterfactualGenerator(model, self.split, self.valid_ranges)
            for run in RUN_FEATURES:
                results[(model.name, run)] = self.store.get(generator, run, self.X)
        table = pd.DataFrame(
            [
                self.metrics(model, results[(model.name, run)])
                for model in self.models
                for run in RUN_FEATURES
            ]
        )
        save_table(table, self.tables_dir / "tabla_contrafactuales.csv", CSV_FLOAT_FORMAT)
        save_table(
            self._formatted_table(table), self.tables_dir / "tabla_contrafactuales_formateada.csv"
        )
        save_table(
            self._example_table(results), self.tables_dir / "tabla_contrafactual_ejemplo.csv"
        )
        save_table(self._times_table(results), self.tables_dir / "tabla_tiempos.csv")
        return table

    def _all(self, counterfactuals: Counterfactuals) -> tuple[pd.DataFrame, pd.DataFrame]:
        """All counterfactuals of a run next to the original request of each one."""
        found = [(i, cf) for i, cf in counterfactuals.examples.items() if len(cf)]
        cfs = pd.concat([cf for _, cf in found], ignore_index=True)
        originals = pd.concat([self.X.loc[[i] * len(cf)] for i, cf in found], ignore_index=True)
        return cfs, originals

    def proximity(self, cfs: pd.DataFrame, originals: pd.DataFrame) -> np.ndarray:
        """L1 distance with each feature divided by its valid training range. A special code
        that becomes a valid value has no numeric distance and counts as the whole range."""
        distance = (cfs - originals).abs() / self.ranges
        from_code = ~valid_mask(originals) & (cfs != originals)
        return distance.mask(from_code, 1.0).sum(axis=1).to_numpy()

    def metrics(self, model: TrainedModel, counterfactuals: Counterfactuals) -> dict:
        cfs, originals = self._all(counterfactuals)
        if not len(cfs):
            raise ValueError(f"DiCE found no counterfactual in {counterfactuals.run} run")
        changed = cfs != originals
        row = {
            "modelo": MODEL_DISPLAY_NAMES[model.name],
            "ejecucion": RUN_DISPLAY_NAMES[counterfactuals.run],
            "solicitudes": len(self.X),
            "con_contrafactual": sum(len(cf) > 0 for cf in counterfactuals.examples.values())
            / len(self.X),
            "contrafactuales": len(cfs),
            "validez": float(np.mean(model.default_probability(cfs) < DECISION_THRESHOLD)),
            "proximidad": float(np.mean(self.proximity(cfs, originals))),
            "variables_cambiadas": float(changed.sum(axis=1).mean()),
            "desde_codigo_especial": int((~valid_mask(originals) & changed).to_numpy().sum()),
        }
        if counterfactuals.run == "free":
            others = [f for f in FEATURES if f not in MODIFIABLE]
            row["solo_modificables"] = float((~changed[others].any(axis=1)).mean())
        else:
            reduces, n_changes = self._risk_reducing_changes(cfs, originals)
            row |= {"cambios_endeudamiento": n_changes, "reducen_riesgo": reduces}
            row |= self._increases(cfs, originals)
        logger.info(
            "  %-20s %-11s found %.0f%%, valid %.0f%%, proximity %.2f, %.1f features changed",
            row["modelo"],
            row["ejecucion"],
            100 * row["con_contrafactual"],
            100 * row["validez"],
            row["proximidad"],
            row["variables_cambiadas"],
        )
        return row

    @staticmethod
    def _risk_reducing_changes(cfs: pd.DataFrame, originals: pd.DataFrame) -> tuple[float, int]:
        """Share of changes in the debt features with an expected direction that lower the
        risk. A special code that becomes a valid value has no direction and is left out."""
        signs, valid_from = [], valid_mask(originals)
        for feature in MODIFIABLE:
            if EXPECTED_DIRECTION[feature] not in RISK_REDUCING_SIGN:
                continue
            moved = (cfs[feature] != originals[feature]) & valid_from[feature]
            change = np.sign(cfs.loc[moved, feature] - originals.loc[moved, feature])
            signs.extend(change == RISK_REDUCING_SIGN[EXPECTED_DIRECTION[feature]])
        return (float(np.mean(signs)) if signs else np.nan), len(signs)

    @staticmethod
    def _increases(cfs: pd.DataFrame, originals: pd.DataFrame) -> dict:
        """Share of counterfactuals that raise at least one modifiable feature (all of them
        measure debt), and share of rises among the changes of each modifiable feature with
        no expected direction. A special code that becomes a valid value is not a rise."""
        valid_from = valid_mask(originals)
        rises = (cfs[MODIFIABLE] > originals[MODIFIABLE]) & valid_from[MODIFIABLE]
        row = {"suben_alguna": float(rises.any(axis=1).mean())}
        for feature in MODIFIABLE:
            if EXPECTED_DIRECTION[feature] in RISK_REDUCING_SIGN:
                continue
            moved = (cfs[feature] != originals[feature]) & valid_from[feature]
            row |= {
                f"cambios_{feature}": int(moved.sum()),
                f"suben_{feature}": float(rises.loc[moved, feature].mean())
                if moved.any()
                else np.nan,
            }
        return row

    def _formatted_table(self, table: pd.DataFrame) -> pd.DataFrame:
        def percentage(value: float) -> str:
            return NOT_APPLICABLE if pd.isna(value) else spanish_percentage(value)

        return pd.DataFrame(
            {
                "Modelo": table["modelo"],
                "Ejecución": table["ejecucion"],
                "Con contrafactual": table["con_contrafactual"].map(percentage),
                "Validez": table["validez"].map(percentage),
                "Proximidad (L1)": table["proximidad"].map(spanish_number),
                "Variables cambiadas": table["variables_cambiadas"].map(
                    lambda v: spanish_number(v, 2)
                ),
                "Solo modificables": table["solo_modificables"].map(percentage),
                "Reducen el riesgo": table["reducen_riesgo"].map(percentage),
                "Suben alguna variable": table["suben_alguna"].map(percentage),
            }
            | {
                f"Suben {feature}": table[f"suben_{feature}"].map(percentage)
                for feature in MODIFIABLE
                if EXPECTED_DIRECTION[feature] not in RISK_REDUCING_SIGN
            }
        )

    def example_request(self, results: dict[tuple[str, str], Counterfactuals]) -> int:
        """First sampled request with a valid restricted counterfactual for every model."""
        for i in self.X.index:
            if all(
                self._closest_valid(m, results[(m.name, "restricted")], i) is not None
                for m in self.models
            ):
                return int(i)
        raise ValueError("No request has a restricted counterfactual for every model")

    def _closest_valid(
        self, model: TrainedModel, counterfactuals: Counterfactuals, request: int
    ) -> pd.Series | None:
        cfs = counterfactuals.examples[request]
        if not len(cfs):
            return None
        cfs = cfs[model.default_probability(cfs) < DECISION_THRESHOLD]
        if not len(cfs):
            return None
        originals = self.X.loc[[request] * len(cfs)].reset_index(drop=True)
        return cfs.reset_index(drop=True).iloc[
            int(np.argmin(self.proximity(cfs.reset_index(drop=True), originals)))
        ]

    def _example_table(self, results: dict[tuple[str, str], Counterfactuals]) -> pd.DataFrame:
        request = self.example_request(results)
        original = self.X.loc[request]
        models = {m.name: m for m in self.models}
        closest = {
            name: self._closest_valid(model, results[(name, "restricted")], request)
            for name, model in models.items()
        }
        changed = [f for f in FEATURES if any(cf[f] != original[f] for cf in closest.values())]
        logger.info("Example request: test index %d, changed features %s", request, changed)
        table = pd.DataFrame(
            {"Variable": changed, "Valor original": original[changed].to_numpy()}
            | {MODEL_DISPLAY_NAMES[name]: cf[changed].to_numpy() for name, cf in closest.items()}
        )
        probability_row = {"Variable": "Probabilidad de impago", "Valor original": ""} | {
            MODEL_DISPLAY_NAMES[name]: (
                f"{spanish_number(models[name].default_probability(self.X.loc[[request]])[0], 4)}"
                f" → {spanish_number(models[name].default_probability(cf.to_frame().T)[0], 4)}"
            )
            for name, cf in closest.items()
        }
        return pd.concat([table, pd.DataFrame([probability_row])], ignore_index=True)

    @staticmethod
    def _times_table(results: dict[tuple[str, str], Counterfactuals]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "modelo": MODEL_DISPLAY_NAMES[c.model],
                    "ejecucion": RUN_DISPLAY_NAMES[c.run],
                    "segundos": round(c.seconds, 1),
                }
                for c in results.values()
            ]
        )
