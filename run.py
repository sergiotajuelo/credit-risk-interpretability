import argparse
import logging
import time

from src.calibration import CalibrationAnalysis
from src.config import MAIN_MODELS
from src.conformal import ConformalAnalysis
from src.counterfactuals import CounterfactualAnalysis
from src.data import HelocDataset
from src.eda import ExploratoryAnalysis
from src.evaluation import ModelEvaluator
from src.explanation_quality import ExplanationQuality
from src.models import ModelTrainer
from src.partition import PartitionSummary
from src.threshold import ThresholdTuner

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HELOC interpretability experiment.")
    parser.add_argument(
        "--retrain", action="store_true", help="retrain all models even if saved ones exist"
    )
    args = parser.parse_args()

    # force=True: importing PiML already attaches a handler to the root logger.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    logging.getLogger("interpret").setLevel(logging.WARNING)
    start = time.perf_counter()

    logger.info("Step 1/10: loading data")
    dataset = HelocDataset.from_openml()

    logger.info("Step 2/10: splitting data")
    split = dataset.split()
    PartitionSummary(split).run()

    logger.info("Step 3/10: exploratory analysis")
    exploratory_analysis = ExploratoryAnalysis(dataset.X, dataset.y)
    exploratory_analysis.run()
    exploratory_analysis.robustness_table(split.X_train, split.y_train)

    logger.info("Step 4/10: training models")
    trainer = ModelTrainer(split, dataset.special_value_indicators(), retrain=args.retrain)
    models = trainer.train_all()
    main_models = [model for model in models if model.name in MAIN_MODELS]

    logger.info("Step 5/10: evaluating models on the test set")
    ModelEvaluator(models, split).run()

    logger.info("Step 6/10: tuning the decision threshold")
    ThresholdTuner(models, split, refresh_cache=args.retrain).run()

    logger.info("Step 7/10: calibrating probabilities")
    CalibrationAnalysis(main_models, split).run()

    logger.info("Step 8/10: building conformal prediction sets")
    ConformalAnalysis(main_models, split).run()

    logger.info("Step 9/10: measuring explanation quality")
    ExplanationQuality(main_models, split, refresh_cache=args.retrain).run()

    logger.info("Step 10/10: generating counterfactuals")
    CounterfactualAnalysis(main_models, split, refresh_cache=args.retrain).run()

    logger.info("Done in %.1f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
