"""CLI entry point for PySpark ML training, evaluation, prediction, and visualization."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    CHARTS_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_PROCESSED_PATH,
)
from src.ml.train_predict import predict_with_model, train_and_evaluate  # noqa: E402
from src.processing.spark_session import create_spark_session  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ML train/predict workflows."""
    parser = argparse.ArgumentParser(
        description="Train, evaluate, tune, plot, or run inference with PySpark ML models."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "predict"],
        default="train",
        help="Execution mode: 'train' or 'predict' (default: train).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help=f"Input processed Parquet path (default: {DEFAULT_PROCESSED_PATH}).",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["classification", "regression"],
        default="classification",
        help="ML task type in train mode (default: classification).",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        choices=["delta", "score"],
        default="delta",
        help="Regression target mode: 'delta' (predict 3h change) or 'score' (default: delta).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable chronological validation hyperparameter tuning via ParamGridBuilder.",
    )
    parser.add_argument(
        "--use-cv",
        action="store_true",
        help="Use CrossValidator instead of chronological validation when --tune is enabled.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate PNG report charts under --charts-dir after evaluation.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Model save/load path (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help=f"Output prediction path in predict mode (default: {DEFAULT_PREDICTIONS_PATH}).",
    )
    parser.add_argument(
        "--charts-dir",
        type=Path,
        default=CHARTS_DIR,
        help=f"Directory to store PNG charts when --plot is enabled (default: {CHARTS_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Execute PySpark ML training or prediction."""
    args = parse_args(argv)
    spark = create_spark_session(app_name=f"RespiratoryRiskML-{args.mode}")
    try:
        if args.mode == "train":
            summary = train_and_evaluate(
                spark=spark,
                data_path=args.data,
                task=args.task,
                target_mode=args.target_mode,
                tune=args.tune,
                use_cv=args.use_cv,
                model_output_path=args.model,
                plot=args.plot,
                charts_dir=args.charts_dir,
            )
            logger.info("Training summary: %s", summary)
        else:
            preds = predict_with_model(
                spark=spark,
                model_path=args.model,
                data_path=args.data,
                output_path=args.output,
            )
            preds.unpersist()
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
