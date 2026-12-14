"""CLI entry point for the distributed PySpark ETL pipeline."""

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
    DEFAULT_HORIZON_HOURS,
    DEFAULT_PROCESSED_PATH,
    RAW_DATA_DIR,
)
from src.processing.etl_pipeline import run_etl_pipeline  # noqa: E402
from src.processing.spark_session import create_spark_session  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the ETL script."""
    parser = argparse.ArgumentParser(
        description="Run distributed PySpark ETL pipeline and save partitioned Parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Input directory containing raw airkorea/ and kma/ folders (default: {RAW_DATA_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help=f"Output Parquet path (default: {DEFAULT_PROCESSED_PATH}).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON_HOURS,
        help=f"Future prediction horizon in hours for lead target (default: {DEFAULT_HORIZON_HOURS}).",
    )
    parser.add_argument(
        "--inference-only",
        action="store_true",
        help="Preserve latest live rows without future lead targets and allow 1h KMA lag matching.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Execute Spark ETL pipeline."""
    args = parse_args(argv)
    spark = create_spark_session(app_name="RespiratoryRiskETL")
    try:
        df = run_etl_pipeline(
            spark=spark,
            input_dir=args.input,
            output_path=args.output,
            horizon=args.horizon,
            benchmark_cache=True,
            require_lead_target=not args.inference_only,
        )
        total_rows = df.count()
        logger.info("ETL completed successfully. Final cached dataset rows=%d", total_rows)
        df.unpersist()
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
