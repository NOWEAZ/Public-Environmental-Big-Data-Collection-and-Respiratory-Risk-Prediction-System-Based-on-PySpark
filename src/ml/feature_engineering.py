"""PySpark ML feature engineering with Window lag/rolling features and pipeline stages."""

from __future__ import annotations

import math
from typing import List, Sequence

from pyspark.ml import PipelineModel, Transformer
from pyspark.ml.feature import OneHotEncoder, OneHotEncoderModel, StandardScaler, StringIndexer, StringIndexerModel, VectorAssembler
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from config.settings import REGION_CONFIG, UPWIND_REGION_CODES

CATEGORICAL_FEATURE_COLS: List[str] = ["region_code"]

NUMERIC_FEATURE_COLS: List[str] = [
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
    "discomfort_index",
    "temp_range_24h",
    "risk_score",
    "hour_sin",
    "hour_cos",
    "pm10_lag_1h",
    "pm25_lag_1h",
    "risk_score_lag_1h",
    "pm25_lag_3h",
    "risk_score_lag_3h",
    "wsd_lag_1h",
    "pm10_ma_3h",
    "pm25_ma_3h",
    "risk_score_ma_3h",
    "pm10_ma_24h",
    "pm25_ma_24h",
    "pm10_diff_1h",
    "pm25_diff_1h",
    "risk_score_diff_1h",
    "pm25_diff_3h",
    "risk_score_diff_3h",
    "wsd_diff_1h",
    "pm10_humidity_ratio",
    "pm25_humidity_ratio",
    "pm_ratio",
    "temp_humidity_index",
    "wind_dispersion_index",
    # Spatial advection features at time t (zero future leakage)
    "national_pm25_mean",
    "national_risk_mean",
    "region_vs_national_pm25",
    "upwind_pm25_t",
    "upwind_risk_score_t",
    "upwind_pm25_diff_local",
    "upwind_risk_diff_local",
    "upwind_pm25_trend_1h",
    # Wind vector & dynamic wind-aligned spatial advection features at time t
    "wind_u",
    "wind_v",
    "neighbor_pm25_idw",
    "neighbor_risk_idw",
    "wind_upwind_pm25",
    "wind_upwind_risk",
    "wind_upwind_pm25_diff",
    "wind_upwind_risk_diff",
    "wind_upwind_pm25_trend_1h",
    "wind_advection_pm25_flux",
    "wind_advection_risk_flux",
    # KMA 3h ultra-short-term forecast leading features (non-redundant deltas & washout)
    "fcst_t1h_delta",
    "fcst_reh_delta",
    "fcst_wsd_delta",
    "fcst_di_delta",
    "fcst_stagnation_delta",
    "fcst_rain_flag",
    "fcst_washout_interaction",
]


def add_temporal_and_lag_features(df: DataFrame) -> DataFrame:
    """Create calendar, Spark Window rolling/lag, and pollutant-weather interaction features."""
    base = df.withColumn("timestamp_hour", F.col("timestamp_hour").cast("timestamp"))

    # Temporal features
    month_col = F.month("timestamp_hour")
    hour_col = F.hour("timestamp_hour").cast(DoubleType())
    dow_col = F.dayofweek("timestamp_hour").cast(DoubleType())

    enriched = (
        base.withColumn("hour", hour_col)
        .withColumn("day_of_week", dow_col)
        .withColumn(
            "is_weekend",
            F.when(F.dayofweek("timestamp_hour").isin(1, 7), F.lit(1.0)).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "season",
            F.when(month_col.isin(3, 4, 5), F.lit("spring"))
            .when(month_col.isin(6, 7, 8), F.lit("summer"))
            .when(month_col.isin(9, 10, 11), F.lit("autumn"))
            .otherwise(F.lit("winter")),
        )
        .withColumn("hour_sin", F.sin(F.lit(2.0 * math.pi) * hour_col / F.lit(24.0)))
        .withColumn("hour_cos", F.cos(F.lit(2.0 * math.pi) * hour_col / F.lit(24.0)))
    )

    # Spark Window lag & rolling averages per region
    w_order = Window.partitionBy("region_code").orderBy("timestamp_hour")
    w_3h = (
        Window.partitionBy("region_code")
        .orderBy(F.unix_timestamp("timestamp_hour"))
        .rangeBetween(-3 * 3600, 0)
    )
    w_24h = (
        Window.partitionBy("region_code")
        .orderBy(F.unix_timestamp("timestamp_hour"))
        .rangeBetween(-24 * 3600, 0)
    )

    enriched = (
        enriched.withColumn("pm10_lag_1h", F.coalesce(F.lag("pm10", 1).over(w_order), F.col("pm10")))
        .withColumn("pm25_lag_1h", F.coalesce(F.lag("pm25", 1).over(w_order), F.col("pm25")))
        .withColumn(
            "risk_score_lag_1h",
            F.coalesce(F.lag("risk_score", 1).over(w_order), F.col("risk_score")),
        )
        .withColumn("pm25_lag_3h", F.coalesce(F.lag("pm25", 3).over(w_order), F.col("pm25_lag_1h")))
        .withColumn(
            "risk_score_lag_3h",
            F.coalesce(F.lag("risk_score", 3).over(w_order), F.col("risk_score_lag_1h")),
        )
        .withColumn("wsd_lag_1h", F.coalesce(F.lag("wsd", 1).over(w_order), F.col("wsd")))
        .withColumn("pm10_ma_3h", F.avg("pm10").over(w_3h))
        .withColumn("pm25_ma_3h", F.avg("pm25").over(w_3h))
        .withColumn("risk_score_ma_3h", F.avg("risk_score").over(w_3h))
        .withColumn("pm10_ma_24h", F.avg("pm10").over(w_24h))
        .withColumn("pm25_ma_24h", F.avg("pm25").over(w_24h))
        .withColumn("pm10_diff_1h", F.col("pm10") - F.col("pm10_lag_1h"))
        .withColumn("pm25_diff_1h", F.col("pm25") - F.col("pm25_lag_1h"))
        .withColumn("risk_score_diff_1h", F.col("risk_score") - F.col("risk_score_lag_1h"))
        .withColumn("pm25_diff_3h", F.col("pm25") - F.col("pm25_lag_3h"))
        .withColumn("risk_score_diff_3h", F.col("risk_score") - F.col("risk_score_lag_3h"))
        .withColumn("wsd_diff_1h", F.col("wsd") - F.col("wsd_lag_1h"))
    )

    # Pollutant-weather interaction features
    enriched = (
        enriched.withColumn("pm10_humidity_ratio", F.col("pm10") / F.greatest(F.col("reh"), F.lit(1.0)))
        .withColumn("pm25_humidity_ratio", F.col("pm25") / F.greatest(F.col("reh"), F.lit(1.0)))
        .withColumn("pm_ratio", F.col("pm25") / F.greatest(F.col("pm10"), F.lit(1.0)))
        .withColumn("temp_humidity_index", F.col("t1h") * (F.col("reh") / F.lit(100.0)))
        .withColumn("wind_dispersion_index", F.col("pm25") / (F.col("wsd") + F.lit(0.5)))
    )

    # Spatial advection features across regions at time t (no future leakage)
    w_ts = Window.partitionBy("timestamp_hour")
    enriched = (
        enriched.withColumn("national_pm25_mean", F.avg("pm25").over(w_ts))
        .withColumn("national_risk_mean", F.avg("risk_score").over(w_ts))
        .withColumn("region_vs_national_pm25", F.col("pm25") - F.col("national_pm25_mean"))
    )

    upwind_df = (
        enriched.filter(F.col("region_code").isin(*UPWIND_REGION_CODES))
        .groupBy("timestamp_hour")
        .agg(
            F.avg("pm25").alias("_upwind_pm25_raw"),
            F.avg("risk_score").alias("_upwind_risk_raw"),
        )
    )
    enriched = (
        enriched.join(upwind_df, on="timestamp_hour", how="left")
        .withColumn("upwind_pm25_t", F.coalesce(F.col("_upwind_pm25_raw"), F.col("national_pm25_mean")))
        .withColumn(
            "upwind_risk_score_t",
            F.coalesce(F.col("_upwind_risk_raw"), F.col("national_risk_mean")),
        )
        .drop("_upwind_pm25_raw", "_upwind_risk_raw")
        .withColumn("upwind_pm25_diff_local", F.col("upwind_pm25_t") - F.col("pm25"))
        .withColumn("upwind_risk_diff_local", F.col("upwind_risk_score_t") - F.col("risk_score"))
        .withColumn(
            "upwind_pm25_trend_1h",
            F.col("upwind_pm25_t")
            - F.coalesce(F.lag("upwind_pm25_t", 1).over(w_order), F.col("upwind_pm25_t")),
        )
    )

    # Dynamic wind-vector & wind-aligned spatial advection across regions at time t (zero leakage)
    vec_rad = F.radians(F.col("vec"))
    nx_pairs = []
    ny_pairs = []
    for info in REGION_CONFIG.values():
        nx_pairs.extend([F.lit(info["region_code"]), F.lit(float(info["nx"]))])
        ny_pairs.extend([F.lit(info["region_code"]), F.lit(float(info["ny"]))])
    nx_map = F.create_map(*nx_pairs)
    ny_map = F.create_map(*ny_pairs)

    enriched = (
        enriched.withColumn("wind_u", -F.col("wsd") * F.sin(vec_rad))
        .withColumn("wind_v", -F.col("wsd") * F.cos(vec_rad))
        .withColumn("_nx", F.coalesce(nx_map[F.col("region_code")], F.lit(60.0)))
        .withColumn("_ny", F.coalesce(ny_map[F.col("region_code")], F.lit(127.0)))
    )

    dst = enriched.select("region_code", "timestamp_hour", "_nx", "_ny", "vec").alias("dst")
    src = enriched.select("region_code", "timestamp_hour", "_nx", "_ny", "pm25", "risk_score").alias("src")
    dx = F.col("src._nx") - F.col("dst._nx")
    dy = F.col("src._ny") - F.col("dst._ny")
    dist = F.sqrt(dx * dx + dy * dy)
    ux = F.sin(F.radians(F.col("dst.vec")))
    uy = F.cos(F.radians(F.col("dst.vec")))
    cos_align = F.when(dist > F.lit(0.0), (dx * ux + dy * uy) / dist).otherwise(F.lit(0.0))
    w_idw = F.lit(1.0) / (dist + F.lit(2.0))
    w_upwind = F.pow(F.greatest(cos_align, F.lit(0.0)), F.lit(2.0)) / (dist + F.lit(2.0))

    advection_df = (
        dst.join(
            src,
            on=(
                (F.col("dst.timestamp_hour") == F.col("src.timestamp_hour"))
                & (F.col("dst.region_code") != F.col("src.region_code"))
            ),
            how="inner",
        )
        .groupBy(F.col("dst.region_code").alias("region_code"), F.col("dst.timestamp_hour").alias("timestamp_hour"))
        .agg(
            (F.sum(w_idw * F.col("src.pm25")) / F.sum(w_idw)).alias("_neighbor_pm25_idw"),
            (F.sum(w_idw * F.col("src.risk_score")) / F.sum(w_idw)).alias("_neighbor_risk_idw"),
            F.sum(w_upwind).alias("_w_up_sum"),
            F.sum(w_upwind * F.col("src.pm25")).alias("_w_up_pm25_num"),
            F.sum(w_upwind * F.col("src.risk_score")).alias("_w_up_risk_num"),
        )
        .withColumn(
            "_wind_upwind_pm25",
            F.when(F.col("_w_up_sum") > F.lit(1e-9), F.col("_w_up_pm25_num") / F.col("_w_up_sum")),
        )
        .withColumn(
            "_wind_upwind_risk",
            F.when(F.col("_w_up_sum") > F.lit(1e-9), F.col("_w_up_risk_num") / F.col("_w_up_sum")),
        )
        .drop("_w_up_sum", "_w_up_pm25_num", "_w_up_risk_num")
    )

    enriched = (
        enriched.join(advection_df, on=["region_code", "timestamp_hour"], how="left")
        .withColumn("neighbor_pm25_idw", F.coalesce(F.col("_neighbor_pm25_idw"), F.col("pm25")))
        .withColumn("neighbor_risk_idw", F.coalesce(F.col("_neighbor_risk_idw"), F.col("risk_score")))
        .withColumn("wind_upwind_pm25", F.coalesce(F.col("_wind_upwind_pm25"), F.col("neighbor_pm25_idw")))
        .withColumn("wind_upwind_risk", F.coalesce(F.col("_wind_upwind_risk"), F.col("neighbor_risk_idw")))
        .withColumn("wind_upwind_pm25_diff", F.col("wind_upwind_pm25") - F.col("pm25"))
        .withColumn("wind_upwind_risk_diff", F.col("wind_upwind_risk") - F.col("risk_score"))
        .withColumn(
            "wind_upwind_pm25_trend_1h",
            F.col("wind_upwind_pm25")
            - F.coalesce(F.lag("wind_upwind_pm25", 1).over(w_order), F.col("wind_upwind_pm25")),
        )
        .withColumn("wind_advection_pm25_flux", F.col("wsd") * F.col("wind_upwind_pm25_diff"))
        .withColumn("wind_advection_risk_flux", F.col("wsd") * F.col("wind_upwind_risk_diff"))
        .drop(
            "_nx",
            "_ny",
            "_neighbor_pm25_idw",
            "_neighbor_risk_idw",
            "_wind_upwind_pm25",
            "_wind_upwind_risk",
        )
    )

    # KMA 3h weather forecast leading features (graceful fallback if absent in older Parquets)
    for fcst_col, fallback_col in (
        ("fcst_t1h_3h", "t1h"),
        ("fcst_reh_3h", "reh"),
        ("fcst_rn1_3h", "rn1"),
        ("fcst_wsd_3h", "wsd"),
        ("fcst_pty_3h", "pty"),
    ):
        if fcst_col in enriched.columns:
            enriched = enriched.withColumn(fcst_col, F.coalesce(F.col(fcst_col), F.col(fallback_col)))
        else:
            enriched = enriched.withColumn(fcst_col, F.col(fallback_col))

    cur_di = (
        F.lit(0.81) * F.col("t1h")
        + F.lit(0.01) * F.col("reh") * (F.lit(0.99) * F.col("t1h") - F.lit(14.3))
        + F.lit(46.3)
    )
    fcst_di = (
        F.lit(0.81) * F.col("fcst_t1h_3h")
        + F.lit(0.01) * F.col("fcst_reh_3h") * (F.lit(0.99) * F.col("fcst_t1h_3h") - F.lit(14.3))
        + F.lit(46.3)
    )
    enriched = (
        enriched.withColumn("fcst_t1h_delta", F.col("fcst_t1h_3h") - F.col("t1h"))
        .withColumn("fcst_reh_delta", F.col("fcst_reh_3h") - F.col("reh"))
        .withColumn("fcst_wsd_delta", F.col("fcst_wsd_3h") - F.col("wsd"))
        .withColumn("fcst_rain_flag", F.when(F.col("fcst_rn1_3h") > F.lit(0.0), F.lit(1.0)).otherwise(F.lit(0.0)))
        .withColumn("fcst_discomfort_index", F.round(fcst_di, 2))
        .withColumn("fcst_di_delta", fcst_di - cur_di)
        .withColumn(
            "fcst_stagnation_interaction",
            F.col("pm25") / (F.col("fcst_wsd_3h") + F.lit(0.5)),
        )
        .withColumn(
            "fcst_stagnation_delta",
            F.col("fcst_stagnation_interaction") - F.col("wind_dispersion_index"),
        )
        .withColumn("fcst_washout_interaction", F.col("pm25") * F.col("fcst_rain_flag"))
    )

    return enriched


def build_feature_pipeline_stages(
    categorical_cols: Sequence[str] = CATEGORICAL_FEATURE_COLS,
    numeric_cols: Sequence[str] = NUMERIC_FEATURE_COLS,
) -> List[Transformer]:
    """Build Spark ML stages: StringIndexer -> OneHotEncoder -> VectorAssembler -> StandardScaler."""
    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        for col in categorical_cols
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{col}_idx" for col in categorical_cols],
        outputCols=[f"{col}_ohe" for col in categorical_cols],
        handleInvalid="keep",
        dropLast=False,
    )
    assembler = VectorAssembler(
        inputCols=[f"{col}_ohe" for col in categorical_cols] + list(numeric_cols),
        outputCol="raw_features",
        handleInvalid="keep",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True,
    )
    return [*indexers, encoder, assembler, scaler]


def extract_feature_names(
    pipeline_model: PipelineModel,
    categorical_cols: Sequence[str] = CATEGORICAL_FEATURE_COLS,
    numeric_cols: Sequence[str] = NUMERIC_FEATURE_COLS,
) -> List[str]:
    """Reconstruct ordered feature names matching the exact assembled feature vector."""
    indexer_labels: dict[str, List[str]] = {}
    ohe_sizes: dict[str, int] = {}
    for stage in pipeline_model.stages:
        if isinstance(stage, StringIndexerModel):
            indexer_labels[stage.getInputCol()] = list(stage.labels)
        elif isinstance(stage, OneHotEncoderModel):
            drop_last = stage.getDropLast()
            keep_invalid = stage.getHandleInvalid() == "keep"
            for in_col, cat_size in zip(stage.getInputCols(), stage.categorySizes):
                if keep_invalid:
                    vec_size = int(cat_size) if drop_last else int(cat_size) + 1
                else:
                    vec_size = max(int(cat_size) - 1, 0) if drop_last else int(cat_size)
                ohe_sizes[in_col] = max(vec_size, 0)

    names: List[str] = []
    for col in categorical_cols:
        labels = indexer_labels.get(col, [])
        target_size = ohe_sizes.get(f"{col}_idx", len(labels) + 2)
        col_names = [f"{col}={lbl}" for lbl in labels[:target_size]]
        extra_tags = ("__unknown__", "__ohe_invalid__")
        extra_idx = 0
        while len(col_names) < target_size:
            tag = extra_tags[extra_idx] if extra_idx < len(extra_tags) else f"__extra_{extra_idx}__"
            col_names.append(f"{col}={tag}")
            extra_idx += 1
        names.extend(col_names)

    names.extend(numeric_cols)
    return names
