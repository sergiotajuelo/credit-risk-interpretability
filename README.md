**English** | [Español](README.es.md)

# Interpretability in credit risk

Comparison of interpretable models (EBM and GAMI-Net) with a black-box model (XGBoost) explained post hoc, applied to credit risk. This is the Bachelor's thesis (Trabajo Final de Grado) in Computer Engineering at the Universitat Oberta de Catalunya (UOC). Work in progress.

## Dataset

FICO HELOC from OpenML (ID 45553, version FICO-HELOC-cleaned), with 9871 credit applications. It is downloaded automatically the first time the code runs, so no data files are stored in the repository.

## Requirements

- Python 3.10, because PiML, used for GAMI-Net, only publishes packages up to Python 3.10.
- [uv](https://docs.astral.sh/uv/) to manage the environment (on macOS: `brew install uv`).
- On macOS, the OpenMP library that XGBoost and LightGBM load (`brew install libomp`).

Tested on macOS with Apple Silicon.

## Installation and usage

From the repository root, create the environment from scratch and install the dependencies:

```bash
uv python install 3.10
```

```bash
uv venv --python 3.10 .venv
```

```bash
uv pip install --python .venv -r requirements.txt
```

Optionally, install the development tools (ruff, for formatting and linting):

```bash
uv pip install --python .venv -r requirements-dev.txt
```

Check the environment:

```bash
.venv/bin/python smoke_test.py
```

`smoke_test.py` downloads HELOC, makes a stratified 80/20 split (seed 42) and trains logistic regression, XGBoost, EBM and GAMI-Net with default hyperparameters, printing each model's test AUC and training time. It only checks that the environment works; it is not a model comparison.

## Running the experiment

```bash
.venv/bin/python run.py
```

`run.py` is the single entry point. It downloads the dataset, makes a stratified 60/20/20 split into training, calibration and test sets (seed 42), runs the exploratory analysis, trains the models, evaluates them on the test set, tunes the decision threshold, calibrates the probabilities, builds conformal prediction sets, measures the quality of the explanations and generates counterfactuals. While it runs, it prints each step and the main results. The figures are drawn at 15 cm wide, the width they have in the thesis.

The split step writes:

- `results/figures/partition/fig_particion.png` and `results/tables/partition/tabla_particion.csv`: size of each set and number of Good and Bad applications.

The exploratory analysis is descriptive and uses the full dataset (9871 applications); no modelling decision is taken from it. Special codes (-7, -8, -9, and the out-of-range value 9 in `MaxDelq2PublicRecLast12M`) are treated as missing in the figures and summarised in a separate table. It writes:

- `results/figures/eda/fig_distribucion_por_clase_1.png` and `fig_distribucion_por_clase_2.png`: number of Good and Bad applications and default rate by bin for each variable.
- `results/figures/eda/fig_correlacion_objetivo.png` and `results/tables/eda/tabla_correlacion_objetivo.csv`: Spearman correlation of each variable with the target (Bad = 1).
- `results/figures/eda/fig_correlacion.png`: Spearman correlation between the variables.
- `results/tables/eda/tabla_clases_objetivo.csv`: number and percentage of applications of each class.
- `results/tables/eda/tabla_distribucion_por_clase.csv`: the data behind the class distribution figures.
- `results/tables/eda/tabla_monotonia_observada.csv`: observed versus expected monotonic direction for each variable.
- `results/tables/eda/tabla_robustez_monotonia.csv`: the observed directions next to those obtained with the training set only.
- `results/tables/eda/tabla_codigos_especiales.csv`: number of cases and default rate for each special code.

The training step tunes six models with 5-fold stratified cross-validation on the training set: the four main models (logistic regression, XGBoost, EBM and GAMI-Net), and LightGBM and CatBoost, which only take part in the performance comparison and the threshold tuning. Each model is a pipeline whose first step is the special-code encoder, so the replacement medians are computed inside each fold. The best configuration is chosen by log-loss, and AUC is recorded as well. The final pipeline is refitted on the whole training set. It writes:

- `results/models/{logistic_regression,xgboost,ebm,gaminet,lightgbm,catboost}.joblib`: each fitted pipeline with its best hyperparameters and cross-validation metrics.
- `results/tables/models/tabla_ajuste_hiperparametros.csv`: best hyperparameters, cross-validation AUC and log-loss (mean and standard deviation) and search time for each model.

Saved models, cached out-of-fold predictions, explanations and counterfactuals are loaded instead of recomputed, so later runs take about 30 seconds. To retrain all models and refresh the cache:

```bash
.venv/bin/python run.py --retrain
```

Training from scratch takes about 9-11 minutes on a 10-core laptop without a GPU, most of it for GAMI-Net.

The evaluation step scores the six saved models on the test set only (1975 applications), with Bad as the positive class. The hyperparameters are frozen and the calibration set is not used. It computes AUC, Gini, F1 at a fixed threshold of 0.5, Brier score, log-loss and ECE (10 equal-width bins), each with a 95% percentile confidence interval from 1000 bootstrap resamples (seed 42). The resamples are the same for every model, which also gives a confidence interval for the difference between each model and XGBoost; a difference is significant when its interval does not contain 0. It writes:

- `results/tables/evaluation/tabla_metricas_o1.csv`: value and confidence interval of each metric for each model.
- `results/tables/evaluation/tabla_metricas_o1_formateada.csv`: the same results with one row per model and one column per metric, as text in Spanish number format.
- `results/tables/evaluation/tabla_diferencias_xgboost.csv`: difference from XGBoost for each model and metric, with its confidence interval and whether it is significant.
- `results/figures/evaluation/fig_diagramas_fiabilidad.png`: reliability diagram of the four main models, with the number of applications per bin.

The threshold step chooses, for each of the six models, the decision threshold with the highest F1 for Bad (from 0.05 to 0.95 in steps of 0.01). It uses out-of-fold predictions on the training set (5 folds, frozen hyperparameters), cached in `results/cache/`; the fold models are temporary and do not replace the saved ones. The saved models are then measured on the test set with that threshold, on the same bootstrap resamples as before. The first run takes about 4 minutes, most of it for GAMI-Net and EBM. It writes:

- `results/tables/evaluation/tabla_umbrales.csv` and `tabla_umbrales_formateada.csv`: chosen threshold, test F1 with 0.5 and with the chosen threshold, gain, and difference from XGBoost, with confidence intervals.

The calibration step fits Platt scaling, isotonic regression and inductive Venn-ABERS on the calibration set for each of the four main models, and measures ECE, log-loss and Brier score on the test set before and after. It writes:

- `results/tables/calibration/tabla_calibradores.csv` and `tabla_calibradores_formateada.csv`: each metric with its confidence interval, and its difference from the uncalibrated model.
- `results/tables/calibration/tabla_anchura_venn_abers.csv`: width of the Venn-ABERS probability interval [p0, p1].
- `results/figures/calibration/fig_fiabilidad_venn_abers.png`: reliability diagrams before and after Venn-ABERS.

The conformal step builds prediction sets with MAPIE (`lac` method) for the four main models, with the calibration set and a 90% target coverage. It writes:

- `results/tables/calibration/tabla_conforme.csv`: test coverage, mean set size and percentage of sets with one class, two classes and none.

The explanation step explains the four main models on a stratified sample of 200 test applications (seed 42), always over the 23 original variables. SHAP (`PermutationExplainer`, 100 training applications as background) and LIME (`LimeTabularExplainer` on the training set) explain the whole pipeline for all four models; logistic regression, EBM and GAMI-Net also have their own explanation, with each special-code indicator added to its variable. It measures fidelity (change in the probability of Bad when the 3 or 5 most important variables are set to their training median, against 3 or 5 random ones), stability (Spearman correlation with the explanations of 10 noisy copies of each application), agreement between methods (shared variables among the top 5 and, among those, same sign) and coherence with the domain (share of 16 variables whose effect has the direction expected from the FICO data dictionary). Explanations are cached in `results/cache/explanations/`; computing them takes about 20 minutes. It writes:

- `results/tables/explanations/tabla_calidad_explicaciones.csv` and `tabla_calidad_explicaciones_formateada.csv`: fidelity, stability and coherence for each model and method.
- `results/tables/explanations/tabla_acuerdo_metodos.csv`: agreement in variables and in sign for each pair of methods.
- `results/tables/explanations/tabla_coherencia_detalle.csv`: correlation and observed direction for each variable, model and method.
- `results/tables/explanations/tabla_tiempos.csv`: computing time of each set of explanations.
- `results/figures/explanations/fig_calidad_explicaciones.png`: summary of the metrics.
- `results/figures/explanations/fig_explicacion_ejemplo.png`: SHAP explanation of the same denied application according to the four models (10 most important variables).

The counterfactual step takes 100 random test applications (seed 42) among those that all four main models deny (probability of Bad of at least 0.5), and asks DiCE (`random` method, one seed per application) for 3 counterfactuals with the desired class Good. DiCE works on the whole pipeline and the 23 original variables, and each variable may only take values within its range of valid training values, so no special code is proposed. There are two runs per model: free (all variables) and restricted to the 6 modifiable variables. It measures the share of applications with at least one counterfactual, validity (counterfactuals that change the decision, after rounding to integers), proximity (L1 distance with each variable divided by its training range), the mean number of changed variables, in the free run the share of counterfactuals that only change modifiable variables, and in the restricted run the share of changes in debt variables that go in the direction that lowers the risk. Counterfactuals are cached in `results/cache/counterfactuals/`; computing them takes about 1 minute. It writes:

- `results/tables/counterfactuals/tabla_contrafactuales.csv` and `tabla_contrafactuales_formateada.csv`: the metrics for each model and run.
- `results/tables/counterfactuals/tabla_contrafactual_ejemplo.csv`: for one application, its original values and the closest restricted counterfactual of each model in the variables that change.
- `results/tables/counterfactuals/tabla_tiempos.csv`: computing time of each run.

To format and lint the code:

```bash
.venv/bin/ruff format . && .venv/bin/ruff check --fix .
```

## Note on GAMI-Net

GAMI-Net is created with `n_jobs=1`. With more threads the process segfaults, because torch, scikit-learn and XGBoost load different OpenMP runtimes. This setting does not change the model. For the same reason, torch is limited to one thread before predicting with a saved GAMI-Net.

## Repository structure

```
.
├── .gitignore
├── .python-version         Python version used by uv (3.10)
├── LICENSE
├── README.md
├── README.es.md
├── requirements.txt        Pinned runtime dependencies
├── requirements-dev.txt    Development tools (ruff)
├── ruff.toml               Formatting and lint settings
├── run.py                  Entry point of the experiment
├── smoke_test.py           Environment check
└── src/
    ├── __init__.py
    ├── config.py           Constants: seed, special codes, expected directions, output paths
    ├── data.py             Dataset download and train/calibration/test split
    ├── preprocessing.py    Special-code encoder
    ├── reporting.py        Figure style, Spanish number format and saving of figures and tables
    ├── partition.py        Size and class balance of each set
    ├── eda.py              Exploratory analysis
    ├── models.py           Hyperparameter search and training
    ├── evaluation.py       Test-set metrics, bootstrap intervals and reliability diagrams
    ├── threshold.py        Decision threshold chosen with out-of-fold predictions
    ├── calibration.py      Platt, isotonic and Venn-ABERS calibration
    ├── conformal.py        Conformal prediction sets
    ├── explanations.py     SHAP, LIME and own explanations, with their cache
    ├── explanation_quality.py  Fidelity, stability, agreement and coherence of the explanations
    └── counterfactuals.py  DiCE counterfactuals and their actionability
```

## License

MIT. See [LICENSE](LICENSE).
