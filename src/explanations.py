import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state

from src.config import (
    EXPLANATION_CACHE_DIR,
    FEATURES,
    LIME_NUM_SAMPLES,
    MODEL_DISPLAY_NAMES,
    PROJECT_ROOT,
    SEED,
    SHAP_BACKGROUND_SIZE,
    SHAP_MAX_EVALS,
)
from src.models import MODEL_STEP, TrainedModel, limit_torch_threads
from src.preprocessing import invalid_values, original_feature

METHOD_DISPLAY_NAMES = {"shap": "SHAP", "lime": "LIME", "own": "Propia"}
OPAQUE_MODELS = ("xgboost",)

logger = logging.getLogger(__name__)


def explanation_methods(model_name: str) -> list[str]:
    if model_name in OPAQUE_MODELS:
        return ["shap", "lime"]
    return list(METHOD_DISPLAY_NAMES)


def valid_mask(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({f: ~X[f].isin(invalid_values(f)) for f in FEATURES}, index=X.index)


@dataclass
class Explanations:
    """Contributions to the probability of Bad over the 23 original features.

    `perturbed` holds the explanations of the noisy copies used for stability, with shape
    (requests, perturbations, features).
    """

    model: str
    method: str
    index: list[int]
    original: np.ndarray
    perturbed: np.ndarray
    seconds: float


class ModelExplainer:
    """SHAP, LIME and the model's own explanation of one fitted pipeline."""

    def __init__(self, model: TrainedModel, X_train: pd.DataFrame) -> None:
        self.model = model
        self.X_train = X_train
        background = X_train.sample(SHAP_BACKGROUND_SIZE, random_state=SEED)
        masker = shap.maskers.Independent(background, max_samples=SHAP_BACKGROUND_SIZE)
        self.shap_explainer = shap.PermutationExplainer(
            self._shap_function, masker, feature_names=FEATURES, seed=SEED
        )
        self.lime_explainer = LimeTabularExplainer(
            X_train.to_numpy(dtype=float),
            mode="classification",
            feature_names=FEATURES,
            class_names=["Good", "Bad"],
            random_state=SEED,
        )
        self.support = [np.unique(X_train[f].to_numpy(dtype=float)) for f in FEATURES]

    def explain(self, method: str, X: pd.DataFrame, seeds: np.ndarray) -> np.ndarray:
        """`seeds` gives one seed per row, so that each explanation is reproducible on its
        own and does not depend on the order of computation."""
        explain_row = {"shap": self._shap_row, "lime": self._lime_row, "own": None}[method]
        if explain_row is None:
            return self._own(X)
        return np.vstack([explain_row(X.iloc[[i]], int(seeds[i])) for i in range(len(X))])

    def probability(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=FEATURES)
        return self.model.default_probability(X)

    def _shap_function(self, X: np.ndarray) -> np.ndarray:
        return self.probability(X)

    def _shap_row(self, row: pd.DataFrame, seed: int) -> np.ndarray:
        np.random.seed(seed)
        return self.shap_explainer(row, max_evals=SHAP_MAX_EVALS, silent=True).values[0]

    def _lime_row(self, row: pd.DataFrame, seed: int) -> np.ndarray:
        # LIME shares one random generator between the explainer, its discretizer and its
        # linear model, so all three are reset.
        random_state = check_random_state(seed)
        self.lime_explainer.random_state = random_state
        self.lime_explainer.discretizer.random_state = random_state
        self.lime_explainer.base.random_state = random_state
        explanation = self.lime_explainer.explain_instance(
            row.to_numpy(dtype=float)[0],
            self._lime_function,
            labels=(1,),
            num_features=len(FEATURES),
            num_samples=LIME_NUM_SAMPLES,
        )
        contributions = np.zeros(len(FEATURES))
        for feature, weight in explanation.as_map()[1]:
            contributions[feature] = weight
        return contributions

    def _lime_function(self, data: np.ndarray) -> np.ndarray:
        # LIME draws neighbours from a continuous distribution inside each quartile, which
        # yields values such as -7.4 that are neither a special code nor a valid value. They
        # are moved to the nearest training value; row 0 is the request itself and is kept.
        neighbours = data[1:].copy()
        for j, values in enumerate(self.support):
            positions = np.clip(np.searchsorted(values, neighbours[:, j]), 1, len(values) - 1)
            lower, upper = values[positions - 1], values[positions]
            closer_to_lower = neighbours[:, j] - lower <= upper - neighbours[:, j]
            neighbours[:, j] = np.where(closer_to_lower, lower, upper)
        p = self.probability(np.vstack([data[:1], neighbours]))
        return np.column_stack([1 - p, p])

    def _own(self, X: pd.DataFrame) -> np.ndarray:
        """Logit contributions on the 36 inputs, with each indicator added to its feature."""
        limit_torch_threads()
        steps = self.model.estimator
        estimator = steps.named_steps[MODEL_STEP]
        Z = steps[:-1].transform(X)
        if self.model.name == "logistic_regression":
            names = list(steps.named_steps["encoder"].get_feature_names_out())
            return _to_original(Z * estimator.coef_[0], names)
        names = list(Z.columns)
        if self.model.name == "ebm":
            # An interaction is split evenly between its two features.
            terms = estimator.eval_terms(Z)
            contributions = np.zeros((len(X), len(names)))
            for t, features in enumerate(estimator.term_features_):
                for j in features:
                    contributions[:, j] += terms[:, t] / len(features)
            return _to_original(contributions, names)
        if self.model.name == "gaminet":
            return _to_original(estimator.get_main_effect_raw_output(Z.to_numpy()), names)
        raise ValueError(f"{self.model.name} has no own explanation")


def _to_original(contributions: np.ndarray, input_names: list[str]) -> np.ndarray:
    columns = [FEATURES.index(original_feature(name)) for name in input_names]
    totals = np.zeros((len(contributions), len(FEATURES)))
    np.add.at(totals.T, columns, np.asarray(contributions).T)
    return totals


class ExplanationStore:
    """Computes explanations once and keeps them in results/cache/explanations."""

    def __init__(self, cache_dir: Path = EXPLANATION_CACHE_DIR, refresh: bool = False) -> None:
        self.cache_dir = cache_dir
        self.refresh = refresh

    def get(
        self,
        explainer: ModelExplainer,
        method: str,
        X: pd.DataFrame,
        X_perturbed: np.ndarray,
    ) -> Explanations:
        name = explainer.model.name
        path = self.cache_dir / f"{name}_{method}.joblib"
        index = [int(i) for i in X.index]
        if path.exists() and not self.refresh:
            cached = joblib.load(path)
            if cached.index == index and cached.perturbed.shape[:2] == X_perturbed.shape[:2]:
                logger.info("Loaded cached explanations %s", path.relative_to(PROJECT_ROOT))
                return cached
        label = f"{METHOD_DISPLAY_NAMES[method]} on {MODEL_DISPLAY_NAMES[name]}"
        logger.info("Computing %s for %d requests", label, len(X))
        start = time.perf_counter()
        # Each request gets its own seed: with a shared one, LIME would reuse the same random
        # neighbours for every request and its noise would look like a consistent effect.
        # The perturbed copies of a request keep its seed, so stability measures only the
        # effect of the noise in the input.
        seeds = SEED + np.asarray(index)
        original = explainer.explain(method, X, seeds)
        n_requests, n_perturbations, _ = X_perturbed.shape
        flat = pd.DataFrame(X_perturbed.reshape(-1, len(FEATURES)), columns=FEATURES)
        perturbed_seeds = np.repeat(seeds[:n_requests], n_perturbations)
        perturbed = explainer.explain(method, flat, perturbed_seeds).reshape(
            n_requests, n_perturbations, -1
        )
        explanations = Explanations(
            name, method, index, original, perturbed, time.perf_counter() - start
        )
        logger.info("  %s took %.0f s", label, explanations.seconds)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(explanations, path)
        return explanations
