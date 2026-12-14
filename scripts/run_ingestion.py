"""CLI entry point for data ingestion (real Open API or mock generation)."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEFAULT_REGIONS, RAW_DATA_DIR  # noqa: E402
from src.ingestion.airkorea_client import AirKoreaClient  # noqa: E402
from src.ingestion.kma_weather_client import KMAWeatherClient  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the ingestion script."""
    parser = argparse.ArgumentParser(
        description="Collect AirKorea and KMA weather data (API or Mock mode)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["api", "mock", "history"],
        required=True,
        help="Ingestion mode: 'api' (live 1h), 'history' (real multi-day API), or 'mock'.",
    )
    parser.add_argument(
        "--regions",
        type=str,
        default=",".join(DEFAULT_REGIONS),
        help="Comma-separated list of Korean sido names (default: 서울,경기,충북,부산).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of days to collect/generate in history or mock mode (default: 30).",
    )
    parser.add_argument(
        "--stations-per-region",
        type=int,
        default=3,
        help="Maximum active AirKorea stations per region in history mode (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Root output directory for raw JSONL files (default: {RAW_DATA_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible mock data generation (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Run data ingestion according to CLI arguments."""
    args = parse_args(argv)
    regions = [item.strip() for item in args.regions.split(",") if item.strip()]
    if not regions:
        raise ValueError("At least one region must be specified via --regions.")

    air_client = AirKoreaClient()
    kma_client = KMAWeatherClient()

    if args.mode == "mock":
        logger.info(
            "Generating %d days of mock data for regions=%s (seed=%d)...",
            args.days,
            regions,
            args.seed,
        )
        for sub in ("airkorea", "kma"):
            target = args.output_dir / sub
            if target.exists():
                shutil.rmtree(target)

        air_records = air_client.generate_mock_data(regions=regions, days=args.days, seed=args.seed)
        kma_records = kma_client.generate_mock_data(regions=regions, days=args.days, seed=args.seed)
    elif args.mode == "history":
        logger.info(
            "Fetching %d days of historical public Open API data for regions=%s...",
            args.days,
            regions,
        )
        air_records = air_client.fetch_regions_history(
            regions=regions,
            days=args.days,
            stations_per_region=args.stations_per_region,
        )
        kma_records = kma_client.fetch_regions_history(regions=regions, days=args.days)
        for sub in ("airkorea", "kma"):
            target = args.output_dir / sub
            if target.exists():
                shutil.rmtree(target)
    else:
        logger.info("Fetching live Open API data for regions=%s...", regions)
        air_records = air_client.fetch_regions(regions)
        kma_records = kma_client.fetch_regions(regions)

    hourly = args.mode == "api"
    air_files = air_client.save_records(air_records, args.output_dir, hourly_partition=hourly)
    kma_files = kma_client.save_records(kma_records, args.output_dir, hourly_partition=hourly)

    logger.info(
        "Ingestion complete: AirKorea=%d records (%d files), KMA=%d records (%d files) under %s",
        len(air_records),
        len(air_files),
        len(kma_records),
        len(kma_files),
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
