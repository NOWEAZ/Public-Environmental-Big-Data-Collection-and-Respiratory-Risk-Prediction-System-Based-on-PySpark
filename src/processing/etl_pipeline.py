"""Distributed PySpark ETL pipeline for AirKorea and KMA environmental data."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence, Tuple

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from config.settings import DEFAULT_HORIZON_HOURS
from src.visualization.report_charts import StageProfiler, benchmark_cache_effect

logger = logging.getLogger(__name__)

# ==============================================================================
# Explicit Schemas (avoids schema inference overhead)
# ==============================================================================
AIRKOREA_SCHEMA = StructType(
    [
        StructField("source", StringType(), True),
        StructField("region_code", StringType(), False),
        StructField("sido_name", StringType(), True),
        StructField("station_name", StringType(), True),
        StructField("raw_data_time", StringType(), True),
        StructField("timestamp_hour", StringType(), True),
        StructField("pm10", DoubleType(), True),
        StructField("pm25", DoubleType(), True),
        StructField("o3", DoubleType(), True),
        StructField("no2", DoubleType(), True),
        StructField("co", DoubleType(), True),
        StructField("so2", DoubleType(), True),
        StructField("ingested_at", StringType(), True),
    ]
)

KMA_SCHEMA = StructType(
    [
        StructField("source", StringType(), True),
        StructField("region_code", StringType(), False),
        StructField("sido_name", StringType(), True),
        StructField("nx", IntegerType(), True),
        StructField("ny", IntegerType(), True),
        StructField("base_date", StringType(), True),
        StructField("base_time", StringType(), True),
        StructField("timestamp_hour", StringType(), True),
        StructField("t1h", DoubleType(), True),
        StructField("reh", DoubleType(), True),
        StructField("rn1", DoubleType(), True),
        StructField("vec", DoubleType(), True),
        StructField("wsd", DoubleType(), True),
        StructField("pty", DoubleType(), True),
        StructField("fcst_t1h_3h", DoubleType(), True),
        StructField("fcst_reh_3h", DoubleType(), True),
        StructField("fcst_rn1_3h", DoubleType(), True),
        StructField("fcst_wsd_3h", DoubleType(), True),
        StructField("fcst_pty_3h", DoubleType(), True),
        StructField("ingested_at", StringType(), True),
    ]
)

IMPUTE_NUMERIC_COLUMNS: Tuple[str, ...] = (
    "pm10",
    "pm25",
    "o3",
    "no2",
    "co",
    "so2",
    "t1h",
    "reh",
    "rn1",
    "vec",
    "wsd",
    "pty",
    "fcst_t1h_3h",
    "fcst_reh_3h",
    "fcst_rn1_3h",
    "fcst_wsd_3h",
    "fcst_pty_3h",
)


def _valid_range(col_name: str, low: float, high: float) -> Column:
    col = F.col(col_name)
    return F.when((col >= F.lit(low)) & (col <= F.lit(high)), col).otherwise(F.lit(None).cast(DoubleType()))


def _parse_airkorea_timestamp(ts_col: str = "timestamp_hour", raw_col: str = "raw_data_time") -> Column:
    """Parse AirKorea timestamp_hour defensively, handling 'YYYY-MM-DD 24:00'."""
    direct_ts = F.to_timestamp(F.col(ts_col), "yyyy-MM-dd HH:mm:ss")
    raw_trimmed = F.trim(F.col(raw_col))
    midnight_24 = F.when(
        raw_trimmed.endswith("24:00"),
        F.date_add(F.to_date(F.substring(raw_trimmed, 1, 10), "yyyy-MM-dd"), 1).cast("timestamp"),
    ).otherwise(F.to_timestamp(raw_trimmed, "yyyy-MM-dd HH:mm"))
    return F.coalesce(direct_ts, midnight_24)


def load_raw_data(spark: SparkSession, raw_dir: Path) -> Tuple[DataFrame, DataFrame]:
    """Load raw AirKorea and KMA JSONL files with explicit schemas."""
    air_dir = raw_dir / "airkorea"
    kma_dir = raw_dir / "kma"
    if not air_dir.exists() or not kma_dir.exists():
        raise FileNotFoundError(
            f"Expected 'airkorea' and 'kma' subdirectories inside '{raw_dir}'."
        )

    air_df = (
        spark.read.option("recursiveFileLookup", "true")
        .schema(AIRKOREA_SCHEMA)
        .json(str(air_dir))
    )
    kma_df = (
        spark.read.option("recursiveFileLookup", "true")
        .schema(KMA_SCHEMA)
        .json(str(kma_dir))
    )
    return air_df, kma_df


def clean_and_aggregate_airkorea(df: DataFrame) -> DataFrame:
    """Filter anomalous AirKorea readings and aggregate stations by (region_code, timestamp_hour)."""
    cleaned = (
        df.withColumn("timestamp_hour", _parse_airkorea_timestamp("timestamp_hour", "raw_data_time"))
        .filter(F.col("region_code").isNotNull() & F.col("timestamp_hour").isNotNull())
        .withColumn("pm10", _valid_range("pm10", 0.0, 1000.0))
        .withColumn("pm25", _valid_range("pm25", 0.0, 500.0))
        .withColumn("o3", _valid_range("o3", 0.0, 1.0))
        .withColumn("no2", _valid_range("no2", 0.0, 1.0))
        .withColumn("co", _valid_range("co", 0.0, 50.0))
        .withColumn("so2", _valid_range("so2", 0.0, 1.0))
    )

    aggregated = cleaned.groupBy("region_code", "sido_name", "timestamp_hour").agg(
        F.avg("pm10").alias("pm10"),
        F.avg("pm25").alias("pm25"),
        F.avg("o3").alias("o3"),
        F.avg("no2").alias("no2"),
        F.avg("co").alias("co"),
        F.avg("so2").alias("so2"),
        F.count("station_name").cast(IntegerType()).alias("station_count"),
    )
    return aggregated


def clean_kma(df: DataFrame) -> DataFrame:
    """Filter anomalous KMA observations and deduplicate by (region_code, timestamp_hour)."""
    cleaned = (
        df.withColumn("timestamp_hour", F.to_timestamp(F.col("timestamp_hour"), "yyyy-MM-dd HH:mm:ss"))
        .filter(F.col("region_code").isNotNull() & F.col("timestamp_hour").isNotNull())
        .withColumn("t1h", _valid_range("t1h", -50.0, 55.0))
        .withColumn("reh", _valid_range("reh", 0.0, 100.0))
        .withColumn("rn1", _valid_range("rn1", 0.0, 300.0))
        .withColumn("vec", _valid_range("vec", 0.0, 360.0))
        .withColumn("wsd", _valid_range("wsd", 0.0, 80.0))
        .withColumn("pty", _valid_range("pty", 0.0, 10.0))
        .withColumn("fcst_t1h_3h", _valid_range("fcst_t1h_3h", -50.0, 55.0))
        .withColumn("fcst_reh_3h", _valid_range("fcst_reh_3h", 0.0, 100.0))
        .withColumn("fcst_rn1_3h", _valid_range("fcst_rn1_3h", 0.0, 300.0))
        .withColumn("fcst_wsd_3h", _valid_range("fcst_wsd_3h", 0.0, 80.0))
        .withColumn("fcst_pty_3h", _valid_range("fcst_pty_3h", 0.0, 10.0))
    )

    deduped = cleaned.groupBy("region_code", "timestamp_hour").agg(
        F.avg("t1h").alias("t1h"),
        F.avg("reh").alias("reh"),
        F.avg("rn1").alias("rn1"),
        F.avg("vec").alias("vec"),
        F.avg("wsd").alias("wsd"),
        F.avg("pty").alias("pty"),
        F.avg("fcst_t1h_3h").alias("fcst_t1h_3h"),
        F.avg("fcst_reh_3h").alias("fcst_reh_3h"),
        F.avg("fcst_rn1_3h").alias("fcst_rn1_3h"),
        F.avg("fcst_wsd_3h").alias("fcst_wsd_3h"),
        F.avg("fcst_pty_3h").alias("fcst_pty_3h"),
    )
    # Fallback null forecasts (e.g. if live forecast API failed) to current observation
    deduped = (
        deduped.withColumn("fcst_t1h_3h", F.coalesce(F.col("fcst_t1h_3h"), F.col("t1h")))
        .withColumn("fcst_reh_3h", F.coalesce(F.col("fcst_reh_3h"), F.col("reh")))
        .withColumn("fcst_rn1_3h", F.coalesce(F.col("fcst_rn1_3h"), F.col("rn1")))
        .withColumn("fcst_wsd_3h", F.coalesce(F.col("fcst_wsd_3h"), F.col("wsd")))
        .withColumn("fcst_pty_3h", F.coalesce(F.col("fcst_pty_3h"), F.col("pty")))
    )
    return deduped


def join_spatiotemporal(
    air_df: DataFrame,
    kma_df: DataFrame,
    how: str = "inner",
) -> DataFrame:
    """Join regional AirKorea and KMA datasets on (region_code, timestamp_hour)."""
    return air_df.join(kma_df, on=["region_code", "timestamp_hour"], how=how)


def join_spatiotemporal_live(
    air_df: DataFrame,
    kma_df: DataFrame,
    max_lag_seconds: int = 3600,
) -> DataFrame:
    """Join AirKorea with the latest KMA observation within `max_lag_seconds` (for live inference).

    Absorbs the 1-hour publication lag where AirKorea reports HH:00 before KMA's HH:00 release.
    """
    air = air_df.alias("air")
    kma = kma_df.alias("kma")
    lag_sec = F.unix_timestamp(F.col("air.timestamp_hour")) - F.unix_timestamp(
        F.col("kma.timestamp_hour")
    )
    matched = air.join(
        kma,
        on=(
            (F.col("air.region_code") == F.col("kma.region_code"))
            & (F.col("kma.timestamp_hour") <= F.col("air.timestamp_hour"))
            & (lag_sec <= F.lit(max_lag_seconds))
        ),
        how="inner",
    )
    w_latest = Window.partitionBy("air.region_code", "air.timestamp_hour").orderBy(
        F.desc("kma.timestamp_hour")
    )
    kma_cols = [c for c in kma_df.columns if c not in ("region_code", "timestamp_hour")]
    return (
        matched.withColumn("_kma_rank", F.row_number().over(w_latest))
        .filter(F.col("_kma_rank") == 1)
        .select(
            *[F.col(f"air.{c}").alias(c) for c in air_df.columns],
            *[F.col(f"kma.{c}").alias(c) for c in kma_cols],
        )
    )


def impute_missing_distributed(
    df: DataFrame,
    numeric_cols: Sequence[str] = IMPUTE_NUMERIC_COLUMNS,
) -> DataFrame:
    """Impute nulls purely in Spark using lag/lead neighbor mean -> regional mean -> distributed global mean."""
    w_time = Window.partitionBy("region_code").orderBy("timestamp_hour")
    w_region = Window.partitionBy("region_code")

    present_cols = [col_name for col_name in numeric_cols if col_name in df.columns]
    global_means = {}
    if present_cols:
        agg_row = df.agg(*[F.avg(c).alias(c) for c in present_cols]).first()
        if agg_row is not None:
            global_means = {
                c: (float(agg_row[c]) if agg_row[c] is not None else 0.0)
                for c in present_cols
            }

    result = df
    for col_name in present_cols:
        prev_val = F.lag(col_name, 1).over(w_time)
        next_val = F.lead(col_name, 1).over(w_time)
        neighbor_interp = (
            F.when(prev_val.isNotNull() & next_val.isNotNull(), (prev_val + next_val) / 2.0)
            .otherwise(F.coalesce(prev_val, next_val))
        )
        region_mean = F.avg(col_name).over(w_region)
        global_fallback = F.lit(global_means.get(col_name, 0.0)).cast(DoubleType())

        result = result.withColumn(
            col_name,
            F.coalesce(F.col(col_name), neighbor_interp, region_mean, global_fallback),
        )
    return result


def _piecewise_cai_score(col_expr: Column, b1: float, b2: float, b3: float, b4: float) -> Column:
    """Map pollutant concentration to a 0~75 scale approximating Korea CAI breakpoints."""
    return (
        F.when(col_expr <= b1, (col_expr / F.lit(b1)) * F.lit(18.75))
        .when(
            col_expr <= b2,
            F.lit(18.75) + ((col_expr - F.lit(b1)) / F.lit(b2 - b1)) * F.lit(18.75),
        )
        .when(
            col_expr <= b3,
            F.lit(37.5) + ((col_expr - F.lit(b2)) / F.lit(b3 - b2)) * F.lit(18.75),
        )
        .otherwise(
            F.least(
                F.lit(75.0),
                F.lit(56.25) + ((col_expr - F.lit(b3)) / F.lit(b4 - b3)) * F.lit(18.75),
            )
        )
    )


def compute_risk_and_lead_target(
    df: DataFrame,
    horizon: int = DEFAULT_HORIZON_HOURS,
    require_lead_target: bool = True,
) -> DataFrame:
    """Compute current CAI+DI risk_score/risk_level and lead(horizon) targets without leakage."""
    if horizon <= 0:
        raise ValueError("`horizon` must be a positive integer.")

    # Discomfort Index: DI = 0.81*T + 0.01*H*(0.99*T - 14.3) + 46.3
    di_expr = (
        F.lit(0.81) * F.col("t1h")
        + F.lit(0.01) * F.col("reh") * (F.lit(0.99) * F.col("t1h") - F.lit(14.3))
        + F.lit(46.3)
    )

    w_24h = (
        Window.partitionBy("region_code")
        .orderBy(F.unix_timestamp("timestamp_hour"))
        .rangeBetween(-86400, 0)
    )

    enriched = (
        df.withColumn("discomfort_index", F.round(di_expr, 2))
        .withColumn(
            "temp_range_24h",
            F.round(F.max("t1h").over(w_24h) - F.min("t1h").over(w_24h), 2),
        )
    )

    pm10_score = _piecewise_cai_score(F.col("pm10"), 30.0, 80.0, 150.0, 250.0)
    pm25_score = _piecewise_cai_score(F.col("pm25"), 15.0, 35.0, 75.0, 130.0)
    o3_score = _piecewise_cai_score(F.col("o3"), 0.03, 0.09, 0.15, 0.25)

    air_score = F.least(
        F.lit(75.0),
        F.lit(0.75) * F.greatest(pm10_score, pm25_score, o3_score)
        + F.lit(0.25) * ((pm10_score + pm25_score + o3_score) / F.lit(3.0)),
    )

    # Weather penalty (0 ~ 25): extreme Discomfort Index + dry air + high diurnal range
    di_col = F.col("discomfort_index")
    di_penalty = (
        F.when(di_col < F.lit(55.0), F.least(F.lit(12.0), (F.lit(55.0) - di_col) * F.lit(0.45)))
        .when(di_col > F.lit(75.0), F.least(F.lit(12.0), (di_col - F.lit(75.0)) * F.lit(0.6)))
        .otherwise(F.lit(0.0))
    )
    dry_penalty = F.when(
        F.col("reh") < F.lit(40.0),
        F.least(F.lit(7.0), (F.lit(40.0) - F.col("reh")) * F.lit(0.25)),
    ).otherwise(F.lit(0.0))
    range_penalty = F.when(
        F.col("temp_range_24h") > F.lit(8.0),
        F.least(F.lit(6.0), (F.col("temp_range_24h") - F.lit(8.0)) * F.lit(0.6)),
    ).otherwise(F.lit(0.0))

    weather_score = F.least(F.lit(25.0), di_penalty + dry_penalty + range_penalty)
    risk_score_expr = F.round(F.least(F.lit(100.0), F.greatest(F.lit(0.0), air_score + weather_score)), 2)

    enriched = enriched.withColumn("risk_score", risk_score_expr).withColumn(
        "risk_level",
        F.when(F.col("risk_score") < F.lit(25.0), F.lit(0))
        .when(F.col("risk_score") < F.lit(50.0), F.lit(1))
        .when(F.col("risk_score") < F.lit(75.0), F.lit(2))
        .otherwise(F.lit(3))
        .cast(IntegerType()),
    )

    # Lead target (t + horizon) with strict hourly continuity check to prevent target leakage
    w_lead = Window.partitionBy("region_code").orderBy("timestamp_hour")
    lead_ts = F.lead("timestamp_hour", horizon).over(w_lead)
    lead_score = F.lead("risk_score", horizon).over(w_lead)
    lead_level = F.lead("risk_level", horizon).over(w_lead)
    expected_gap_sec = horizon * 3600
    is_contiguous = (F.unix_timestamp(lead_ts) - F.unix_timestamp("timestamp_hour")) == F.lit(
        expected_gap_sec
    )

    result = (
        enriched.withColumn(
            "target_risk_score",
            F.when(is_contiguous, lead_score).otherwise(F.lit(None).cast(DoubleType())),
        )
        .withColumn(
            "target_risk_level",
            F.when(is_contiguous, lead_level).otherwise(F.lit(None).cast(IntegerType())),
        )
        .withColumn(
            "target_risk_delta",
            F.when(is_contiguous, F.round(lead_score - F.col("risk_score"), 2)).otherwise(
                F.lit(None).cast(DoubleType())
            ),
        )
        .withColumn("target_horizon_hours", F.lit(horizon).cast(IntegerType()))
        .withColumn("year", F.year("timestamp_hour"))
        .withColumn("month", F.month("timestamp_hour"))
    )
    if require_lead_target:
        result = result.filter(
            F.col("target_risk_score").isNotNull() & F.col("target_risk_level").isNotNull()
        )
    return result


def run_etl_pipeline(
    spark: SparkSession,
    input_dir: Path,
    output_path: Path,
    horizon: int = DEFAULT_HORIZON_HOURS,
    benchmark_cache: bool = True,
    require_lead_target: bool = True,
) -> DataFrame:
    """Execute the end-to-end distributed Spark ETL pipeline and write partitioned Parquet."""
    profiler = StageProfiler()
    with profiler.track("etl_load_transform"):
        raw_air_df, raw_kma_df = load_raw_data(spark, input_dir)
        air_agg = clean_and_aggregate_airkorea(raw_air_df)
        kma_clean = clean_kma(raw_kma_df)
        joined = (
            join_spatiotemporal(air_agg, kma_clean, how="inner")
            if require_lead_target
            else join_spatiotemporal_live(air_agg, kma_clean, max_lag_seconds=3600)
        )
        imputed = impute_missing_distributed(joined)
        final_df = compute_risk_and_lead_target(
            imputed,
            horizon=horizon,
            require_lead_target=require_lead_target,
        )

    if benchmark_cache:
        benchmark_cache_effect(final_df, label="etl_final")
        final_df = final_df.cache()
    else:
        final_df = final_df.cache()
        row_count = final_df.count()
        logger.info("[ETL Action] Materialized %d rows into Spark cache.", row_count)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    t_write = time.perf_counter()
    (
        final_df.withColumn("timestamp_hour", F.col("timestamp_hour").cast("timestamp_ntz"))
        .write.mode("overwrite")
        .partitionBy("year", "month", "region_code")
        .parquet(str(output_path))
    )
    logger.info(
        "[ETL Action] Wrote partitioned Parquet to '%s' in %.3fs.",
        output_path,
        time.perf_counter() - t_write,
    )
    return final_df
