from pathlib import Path

SEED = 42
OPENML_DATA_ID = 45553
TARGET = "RiskPerformance"
POSITIVE_CLASS = "Bad"
SPECIAL_CODES = (-7, -8, -9)

EXPECTED_DIRECTION = {
    "ExternalRiskEstimate": "decreasing",
    "MSinceOldestTradeOpen": "decreasing",
    "MSinceMostRecentTradeOpen": "decreasing",
    "AverageMInFile": "decreasing",
    "NumSatisfactoryTrades": "decreasing",
    "NumTrades60Ever2DerogPubRec": "decreasing",
    "NumTrades90Ever2DerogPubRec": "decreasing",
    "PercentTradesNeverDelq": "decreasing",
    "MSinceMostRecentDelq": "decreasing",
    "MaxDelq2PublicRecLast12M": "decreasing",
    "MaxDelqEver": "decreasing",
    "NumTotalTrades": "none",
    "NumTradesOpeninLast12M": "increasing",
    "PercentInstallTrades": "none",
    "MSinceMostRecentInqexcl7days": "decreasing",
    "NumInqLast6M": "increasing",
    "NumInqLast6Mexcl7days": "increasing",
    "NetFractionRevolvingBurden": "increasing",
    "NetFractionInstallBurden": "increasing",
    "NumRevolvingTradesWBalance": "none",
    "NumInstallTradesWBalance": "none",
    "NumBank2NatlTradesWHighUtilization": "increasing",
    "PercentTradesWBalance": "none",
}

# The data contradict the dictionary in these two features, so they are left out of the
# domain-coherence metric.
CONTRADICTORY_FEATURES = ("NumTrades60Ever2DerogPubRec", "NumTrades90Ever2DerogPubRec")
COHERENCE_FEATURES = [
    feature
    for feature, direction in EXPECTED_DIRECTION.items()
    if direction != "none" and feature not in CONTRADICTORY_FEATURES
]

MODIFIABLE = [
    "NetFractionRevolvingBurden",
    "NetFractionInstallBurden",
    "NumRevolvingTradesWBalance",
    "NumInstallTradesWBalance",
    "NumBank2NatlTradesWHighUtilization",
    "PercentTradesWBalance",
]

FEATURES = list(EXPECTED_DIRECTION)

# MaxDelq2PublicRecLast12M == 9 is outside the ordered range 0-7 of the data dictionary,
# so it is handled like a special code.
OUT_OF_RANGE_FEATURE = "MaxDelq2PublicRecLast12M"
OUT_OF_RANGE_VALUE = 9

EXPECTED_N_ROWS = 9871
EXPECTED_N_FEATURES = 23
EXPECTED_N_INDICATORS = 13

TEST_SIZE = 0.20
# Fraction of the remaining 80% that goes to calibration, giving a 60/20/20 split.
CALIBRATION_SIZE = 0.25

EDA_MAX_DISTINCT_FOR_VALUE_BINS = 12
EDA_N_QUANTILE_BINS = 10
EDA_MONOTONICITY_RHO_THRESHOLD = 0.5
EDA_HIGH_CORRELATION_THRESHOLD = 0.8
EDA_CORRELATION_LABEL_THRESHOLD = 0.6
FIGURE_DPI = 200
FIGURE_WIDTH_CM = 15

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
EDA_FIGURES_DIR = RESULTS_DIR / "figures" / "eda"
EDA_TABLES_DIR = RESULTS_DIR / "tables" / "eda"
PARTITION_FIGURES_DIR = RESULTS_DIR / "figures" / "partition"
PARTITION_TABLES_DIR = RESULTS_DIR / "tables" / "partition"
MODELS_DIR = RESULTS_DIR / "models"
MODELS_TABLES_DIR = RESULTS_DIR / "tables" / "models"
EVALUATION_FIGURES_DIR = RESULTS_DIR / "figures" / "evaluation"
EVALUATION_TABLES_DIR = RESULTS_DIR / "tables" / "evaluation"

CALIBRATION_FIGURES_DIR = RESULTS_DIR / "figures" / "calibration"
CALIBRATION_TABLES_DIR = RESULTS_DIR / "tables" / "calibration"
CACHE_DIR = RESULTS_DIR / "cache"

CV_N_SPLITS = 5
N_ITER = {"xgboost": 100, "lightgbm": 50, "catboost": 30}
LOGISTIC_MAX_ITER = 2000

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Regresión logística",
    "xgboost": "XGBoost",
    "ebm": "EBM",
    "gaminet": "GAMI-Net",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}

# LightGBM and CatBoost only take part in the performance comparison (O1).
MAIN_MODELS = ["logistic_regression", "xgboost", "ebm", "gaminet"]

SEARCH_SPACES = {
    "logistic_regression": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 1]},
    "xgboost": {
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1],
        "n_estimators": [200, 400, 800, 1200, 1600],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 5, 10, 20],
        "reg_lambda": [0, 1, 5, 10],
    },
    "ebm": {"interactions": [0, 5, 10, 20], "max_bins": [64, 128, 256]},
    # learning_rates rather than reg_clarity: reg_clarity has no effect without interactions.
    "gaminet": {
        "interact_num": [0, 10],
        "learning_rates": [(0.001, 0.001, 0.0001), (0.005, 0.005, 0.0005)],
    },
    "lightgbm": {
        "num_leaves": [7, 15, 31],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "n_estimators": [200, 400, 800, 1200],
        "min_child_samples": [10, 20, 50],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_lambda": [0, 1, 5, 10],
    },
    "catboost": {
        "depth": [2, 4, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "iterations": [200, 400, 800, 1200],
        "l2_leaf_reg": [1, 3, 5, 10],
    },
}

N_BOOTSTRAP = 1000
DECISION_THRESHOLD = 0.5
ECE_N_BINS = 10
CI_PERCENTILES = (2.5, 97.5)
REFERENCE_MODEL = "xgboost"

THRESHOLD_GRID_MIN = 0.05
THRESHOLD_GRID_MAX = 0.95
THRESHOLD_GRID_STEP = 0.01

CONFORMAL_ALPHA = 0.1

EXPLANATION_FIGURES_DIR = RESULTS_DIR / "figures" / "explanations"
EXPLANATION_TABLES_DIR = RESULTS_DIR / "tables" / "explanations"
EXPLANATION_CACHE_DIR = CACHE_DIR / "explanations"

EXPLANATION_SAMPLE_SIZE = 200
SHAP_BACKGROUND_SIZE = 100
SHAP_MAX_EVALS = 500
LIME_NUM_SAMPLES = 5000
FIDELITY_TOP_K = (3, 5)
FIDELITY_N_RANDOM_DRAWS = 20
STABILITY_N_PERTURBATIONS = 10
STABILITY_NOISE_FRACTION = 0.05
STABILITY_SAMPLE_SIZE = 200
AGREEMENT_TOP_K = 5
COHERENCE_RHO_THRESHOLD = 0.5
EXAMPLE_N_FEATURES = 10
# The data dictionary orders these values only; the others mean "unknown delinquency".
ORDINAL_MONOTONE_VALUES = {
    "MaxDelq2PublicRecLast12M": (0, 1, 2, 3, 4, 7),
    "MaxDelqEver": (2, 3, 4, 5, 6, 8),
}

COUNTERFACTUAL_TABLES_DIR = RESULTS_DIR / "tables" / "counterfactuals"
COUNTERFACTUAL_CACHE_DIR = CACHE_DIR / "counterfactuals"
COUNTERFACTUAL_SAMPLE_SIZE = 100
COUNTERFACTUALS_PER_REQUEST = 3
DICE_METHOD = "random"
