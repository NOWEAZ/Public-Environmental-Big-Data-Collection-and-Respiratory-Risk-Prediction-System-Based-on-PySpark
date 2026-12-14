"""PySpark ML training, chronological validation tuning, baseline comparison, and inference."""

from __future__ import annotations

import json
import logging
from itertools import chain
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
)
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType

from config.settings import CHARTS_DIR, DEFAULT_MODEL_PATH, DEFAULT_PREDICTIONS_PATH, RISK_LEVEL_LABELS
from src.ml.feature_engineering import (
    add_temporal_and_lag_features,
    build_feature_pipeline_stages,
    extract_feature_names,
)
from src.visualization.report_charts import StageProfiler, generate_all_report_charts

logger = logging.getLogger(__name__)


def temporal_train_val_test_split(
    df: DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[DataFrame, DataFrame, DataFrame]:
    """Split dataset strictly by sorted `timestamp_hour` to prevent future leakage."""
    ts_rows = df.select("timestamp_hour").distinct().orderBy("timestamp_hour").collect()
    timestamps = [row["timestamp_hour"] for row in ts_rows]
    n = len(timestamps)
    if n < 6:
        raise ValueError(f"At least 6 distinct hourly timestamps are required for temporal split (got {n}).")

    val_idx = max(1, min(n - 2, int(n * train_ratio)))
    test_idx = max(val_idx + 1, min(n - 1, int(n * (train_ratio + val_ratio))))

    val_start = timestamps[val_idx]
    test_start = timestamps[test_idx]

    train_df = df.filter(F.col("timestamp_hour") < F.lit(val_start))
    val_df = df.filter(
        (F.col("timestamp_hour") >= F.lit(val_start))
        & (F.col("timestamp_hour") < F.lit(test_start))
    )
    test_df = df.filter(F.col("timestamp_hour") >= F.lit(test_start))
    return train_df, val_df, test_df


def add_class_weights(
    df: DataFrame,
    label_col: str = "target_risk_level",
    weight_col: str = "class_weight",
) -> DataFrame:
    """Attach smoothed inverse-frequency class weights in Spark to mitigate class imbalance."""
    counts = {
        int(row[label_col]): int(row["count"])
        for row in df.groupBy(label_col).count().collect()
        if row[label_col] is not None
    }
    if not counts:
        return df.withColumn(weight_col, F.lit(1.0))

    total = sum(counts.values())
    num_classes = len(counts)
    weights: Dict[int, float] = {
        cls: round(min(4.0, (total / (num_classes * cnt)) ** 0.7), 4)
        for cls, cnt in counts.items()
    }
    logger.info("Computed smoothed inverse-frequency class weights: %s (counts=%s)", weights, counts)
    mapping_expr = F.create_map(*chain.from_iterable((F.lit(k), F.lit(v)) for k, v in weights.items()))
    return df.withColumn(weight_col, F.coalesce(mapping_expr[F.col(label_col)], F.lit(1.0)))


def _score_to_level_expr(score_col: Any) -> Any:
    return (
        F.when(score_col < F.lit(25.0), F.lit(0))
        .when(score_col < F.lit(50.0), F.lit(1))
        .when(score_col < F.lit(75.0), F.lit(2))
        .otherwise(F.lit(3))
        .cast(IntegerType())
    )


def _attach_regression_derived_cols(preds: DataFrame, target_mode: str) -> DataFrame:
    """Compute predicted_risk_score, predicted_risk_delta, and predicted_risk_level."""
    if target_mode == "delta":
        pred_delta = F.col("prediction")
        pred_score = F.least(F.lit(100.0), F.greatest(F.lit(0.0), F.col("risk_score") + pred_delta))
    else:
        pred_score = F.least(F.lit(100.0), F.greatest(F.lit(0.0), F.col("prediction")))
        pred_delta = pred_score - F.col("risk_score")

    return (
        preds.withColumn("predicted_risk_delta", F.round(pred_delta, 4))
        .withColumn("predicted_risk_score", F.round(pred_score, 4))
        .withColumn("predicted_risk_level", _score_to_level_expr(F.col("predicted_risk_score")))
    )


def _confusion_matrix_metrics(
    df: DataFrame,
    actual_col: str,
    pred_col: str,
) -> Tuple[List[List[int]], float, float, float]:
    cm_rows = df.groupBy(actual_col, pred_col).count().collect()
    matrix = [[0, 0, 0, 0] for _ in range(4)]
    for row in cm_rows:
        actual = int(row[actual_col])
        pred = int(row[pred_col])
        if 0 <= actual < 4 and 0 <= pred < 4:
            matrix[actual][pred] = int(row["count"])

    per_class_f1: List[float] = []
    for c in range(4):
        tp = matrix[c][c]
        actual_c = sum(matrix[c])
        pred_c = sum(matrix[r][c] for r in range(4))
        if actual_c == 0 and pred_c == 0:
            continue
        prec_c = tp / pred_c if pred_c > 0 else 0.0
        rec_c = tp / actual_c if actual_c > 0 else 0.0
        f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        per_class_f1.append(f1_c)

    macro_f1 = round(sum(per_class_f1) / len(per_class_f1), 4) if per_class_f1 else 0.0
    tp_hr = sum(matrix[r][c] for r in (2, 3) for c in (2, 3))
    actual_hr = sum(matrix[r][c] for r in (2, 3) for c in range(4))
    pred_hr = sum(matrix[r][c] for r in range(4) for c in (2, 3))
    hr_rec = round(tp_hr / actual_hr, 4) if actual_hr > 0 else 0.0
    hr_prec = round(tp_hr / pred_hr, 4) if pred_hr > 0 else 0.0
    return matrix, macro_f1, hr_rec, hr_prec


def _evaluate_classification(predictions: DataFrame) -> Dict[str, Any]:
    """Evaluate 4-class classification predictions (plus auxiliary binary high-risk AUC-ROC)."""
    pred_cast = predictions.withColumn("label_double", F.col("target_risk_level").cast("double"))

    metrics: Dict[str, Any] = {}
    for metric_key, spark_metric in (
        ("accuracy", "accuracy"),
        ("f1", "f1"),
        ("weighted_precision", "weightedPrecision"),
        ("weighted_recall", "weightedRecall"),
    ):
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label_double",
            predictionCol="prediction",
            metricName=spark_metric,
        )
        metrics[metric_key] = round(float(evaluator.evaluate(pred_cast)), 4)

    if "probability" in pred_cast.columns:
        prob_arr = vector_to_array(F.col("probability"))
        high_risk_df = pred_cast.withColumn(
            "high_risk_label",
            F.when(F.col("target_risk_level") >= 2, F.lit(1.0)).otherwise(F.lit(0.0)),
        ).withColumn(
            "high_risk_prob",
            F.coalesce(F.element_at(prob_arr, 3), F.lit(0.0))
            + F.coalesce(F.element_at(prob_arr, 4), F.lit(0.0)),
        )
        if high_risk_df.select("high_risk_label").distinct().count() == 2:
            bin_eval = BinaryClassificationEvaluator(
                rawPredictionCol="high_risk_prob",
                labelCol="high_risk_label",
                metricName="areaUnderROC",
            )
            metrics["high_risk_auc_roc"] = round(float(bin_eval.evaluate(high_risk_df)), 4)

    matrix, macro_f1, hr_rec, hr_prec = _confusion_matrix_metrics(
        pred_cast, actual_col="target_risk_level", pred_col="prediction"
    )
    metrics["confusion_matrix"] = matrix
    metrics["macro_f1"] = macro_f1
    metrics["high_risk_recall"] = hr_rec
    metrics["high_risk_precision"] = hr_prec
    return metrics


def _evaluate_regression(predictions: DataFrame, target_mode: str = "delta") -> Dict[str, Any]:
    """Evaluate regression predictions on score RMSE/MAE/R2, delta R2, and derived 4-class."""
    pred_df = _attach_regression_derived_cols(predictions, target_mode=target_mode).withColumn(
        "score_label_double", F.col("target_risk_score").cast("double")
    )

    metrics: Dict[str, Any] = {}
    for metric_key, spark_metric in (("rmse", "rmse"), ("mae", "mae"), ("r2", "r2")):
        evaluator = RegressionEvaluator(
            labelCol="score_label_double",
            predictionCol="predicted_risk_score",
            metricName=spark_metric,
        )
        val = float(evaluator.evaluate(pred_df))
        metrics[metric_key] = round(val if val == val else 0.0, 4)

    delta_df = pred_df.withColumn(
        "delta_label_double",
        (F.col("target_risk_score") - F.col("risk_score")).cast("double"),
    )
    delta_r2_raw = float(
        RegressionEvaluator(
            labelCol="delta_label_double",
            predictionCol="predicted_risk_delta",
            metricName="r2",
        ).evaluate(delta_df)
    )
    metrics["delta_r2"] = round(delta_r2_raw if delta_r2_raw == delta_r2_raw else 0.0, 4)

    # Derived 4-class metrics from continuous predicted_risk_score
    cls_df = pred_df.withColumn("derived_pred_double", F.col("predicted_risk_level").cast("double")).withColumn(
        "level_label_double", F.col("target_risk_level").cast("double")
    )
    metrics["derived_accuracy"] = round(
        float(
            MulticlassClassificationEvaluator(
                labelCol="level_label_double",
                predictionCol="derived_pred_double",
                metricName="accuracy",
            ).evaluate(cls_df)
        ),
        4,
    )
    matrix, macro_f1, hr_rec, hr_prec = _confusion_matrix_metrics(
        cls_df, actual_col="target_risk_level", pred_col="predicted_risk_level"
    )
    metrics["derived_macro_f1"] = macro_f1
    metrics["derived_high_risk_recall"] = hr_rec
    metrics["derived_high_risk_precision"] = hr_prec
    metrics["confusion_matrix"] = matrix
    return metrics


def _evaluate_persistence_baseline(df: DataFrame, task: str, target_mode: str) -> Dict[str, Any]:
    """Evaluate persistence baseline (predicting current risk_level / risk_score unchanged)."""
    if task == "classification":
        base_preds = df.withColumn("prediction", F.col("risk_level").cast("double"))
        return {"model_name": "PersistenceBaseline", **_evaluate_classification(base_preds)}

    base_preds = df.withColumn(
        "prediction",
        F.lit(0.0) if target_mode == "delta" else F.col("risk_score").cast("double"),
    )
    return {"model_name": "PersistenceBaseline", **_evaluate_regression(base_preds, target_mode=target_mode)}


def _extract_feature_importances(
    model: PipelineModel,
    feature_names: Sequence[str],
) -> List[Tuple[str, float]]:
    """Extract feature importances (or coefficient magnitudes) paired with feature names."""
    estimator = model.stages[-1]
    raw_weights: Optional[List[float]] = None

    if hasattr(estimator, "featureImportances"):
        raw_weights = [float(v) for v in estimator.featureImportances.toArray()]
    elif hasattr(estimator, "coefficientMatrix"):
        mat = estimator.coefficientMatrix.toArray()
        raw_weights = [float(sum(abs(mat[r][c]) for r in range(mat.shape[0]))) for c in range(mat.shape[1])]
    elif hasattr(estimator, "coefficients"):
        raw_weights = [abs(float(v)) for v in estimator.coefficients.toArray()]

    if not raw_weights:
        return []

    if len(feature_names) != len(raw_weights):
        raise ValueError(
            f"Feature name count ({len(feature_names)}) does not match weight vector length ({len(raw_weights)})."
        )
    paired = [
        (name, val)
        for name, val in zip(feature_names, raw_weights)
        if not (name.endswith("=__unknown__") or name.endswith("=__ohe_invalid__"))
    ]
    paired.sort(key=lambda x: x[1], reverse=True)
    return [(name, round(val, 6)) for name, val in paired]


def _selection_score(metrics: Dict[str, Any], task: str) -> float:
    """Return scalar selection score (higher is better) used strictly on validation set."""
    if task == "classification":
        return 0.5 * metrics["f1"] + 0.5 * metrics.get("macro_f1", metrics["f1"])
    return -metrics["rmse"]


def _tune_and_validate_candidate(
    name: str,
    estimator: Any,
    param_grid: Optional[List[Dict[Any, Any]]],
    train_feat_df: DataFrame,
    val_feat_df: DataFrame,
    train_raw_df: DataFrame,
    task: str,
    target_mode: str,
    tune: bool,
    use_cv: bool,
) -> Tuple[Optional[Dict[Any, Any]], Dict[str, Any]]:
    """Tune hyperparameters strictly on chronological train -> val (or CV when requested)."""
    if tune and param_grid and use_cv:
        logger.warning(
            "[%s] CrossValidator performs random K-Fold splits which may introduce temporal "
            "leakage; prefer default chronological validation.",
            name,
        )
        stages = [*build_feature_pipeline_stages(), estimator]
        pipeline = Pipeline(stages=stages)
        if task == "classification":
            cv_eval = MulticlassClassificationEvaluator(
                labelCol="target_risk_level", predictionCol="prediction", metricName="f1"
            )
        else:
            lbl = "target_risk_delta" if target_mode == "delta" else "target_risk_score"
            cv_eval = RegressionEvaluator(labelCol=lbl, predictionCol="prediction", metricName="rmse")

        cv = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=param_grid,
            evaluator=cv_eval,
            numFolds=3,
            seed=42,
        )
        cv_model = cv.fit(train_raw_df)
        best_est = cv_model.bestModel.stages[-1]
        best_param_map = {p: best_est.getOrDefault(p) for p in param_grid[0].keys()}
        val_preds = best_est.transform(val_feat_df)
        val_metrics = (
            _evaluate_classification(val_preds)
            if task == "classification"
            else _evaluate_regression(val_preds, target_mode=target_mode)
        )
        return best_param_map, {"model_name": name, **val_metrics}

    grids_to_try: List[Optional[Dict[Any, Any]]] = (
        list(param_grid) if (tune and param_grid) else [None]
    )
    best_param_map: Optional[Dict[Any, Any]] = None
    best_val_metrics: Optional[Dict[str, Any]] = None

    for param_map in grids_to_try:
        fitted_est = estimator.fit(train_feat_df, param_map) if param_map else estimator.fit(train_feat_df)
        val_preds = fitted_est.transform(val_feat_df)
        metrics = (
            _evaluate_classification(val_preds)
            if task == "classification"
            else _evaluate_regression(val_preds, target_mode=target_mode)
        )
        if best_val_metrics is None or _selection_score(metrics, task) > _selection_score(best_val_metrics, task):
            best_val_metrics = metrics
            best_param_map = param_map

    assert best_val_metrics is not None
    if best_param_map:
        readable = {p.name: v for p, v in best_param_map.items()}
        logger.info("[%s] Best chronological validation params: %s", name, readable)

    return best_param_map, {"model_name": name, **best_val_metrics}


def _build_candidates(
    task: str,
    target_mode: str,
    tune: bool,
) -> List[Tuple[str, Any, Optional[List[Dict[Any, Any]]]]]:
    if task == "classification":
        rf = RandomForestClassifier(
            featuresCol="features",
            labelCol="target_risk_level",
            weightCol="class_weight",
            numTrees=40,
            maxDepth=8,
            seed=42,
        )
        rf_grid = (
            ParamGridBuilder()
            .addGrid(rf.numTrees, [30, 60])
            .addGrid(rf.maxDepth, [6, 10])
            .build()
            if tune
            else None
        )

        lr = LogisticRegression(
            featuresCol="features",
            labelCol="target_risk_level",
            weightCol="class_weight",
            maxIter=50,
            regParam=0.05,
        )
        lr_grid = ParamGridBuilder().addGrid(lr.regParam, [0.01, 0.1]).build() if tune else None
        return [("RandomForestClassifier", rf, rf_grid), ("LogisticRegression", lr, lr_grid)]

    label_col = "target_risk_delta" if target_mode == "delta" else "target_risk_score"
    lin = LinearRegression(
        featuresCol="features",
        labelCol=label_col,
        maxIter=60,
        elasticNetParam=0.0,
        regParam=10.0,
    )
    lin_grid = ParamGridBuilder().addGrid(lin.regParam, [1.0, 10.0, 50.0]).build() if tune else None

    rfr = RandomForestRegressor(
        featuresCol="features",
        labelCol=label_col,
        numTrees=60,
        maxDepth=8,
        featureSubsetStrategy="0.5",
        seed=42,
    )
    rfr_grid = (
        ParamGridBuilder()
        .addGrid(rfr.numTrees, [40, 80])
        .addGrid(rfr.maxDepth, [6, 8])
        .build()
        if tune
        else None
    )

    gbt = GBTRegressor(
        featuresCol="features",
        labelCol=label_col,
        maxIter=40,
        maxDepth=4,
        stepSize=0.05,
        subsamplingRate=0.8,
        seed=42,
    )
    gbt_grid = (
        ParamGridBuilder()
        .addGrid(gbt.maxIter, [30, 50])
        .addGrid(gbt.maxDepth, [3, 4])
        .build()
        if tune
        else None
    )
    return [
        ("LinearRegression", lin, lin_grid),
        ("RandomForestRegressor", rfr, rfr_grid),
        ("GBTRegressor", gbt, gbt_grid),
    ]


def train_and_evaluate(
    spark: SparkSession,
    data_path: Path,
    task: str = "classification",
    target_mode: str = "delta",
    tune: bool = False,
    use_cv: bool = False,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    plot: bool = False,
    charts_dir: Path = CHARTS_DIR,
) -> Dict[str, Any]:
    """Train, chronologically tune, select on validation set, evaluate once on test, and persist."""
    if task not in ("classification", "regression"):
        raise ValueError(f"Unsupported task '{task}'. Choose 'classification' or 'regression'.")
    if target_mode not in ("delta", "score"):
        raise ValueError(f"Unsupported target_mode '{target_mode}'. Choose 'delta' or 'score'.")

    effective_target_mode = "level" if task == "classification" else target_mode
    profiler = StageProfiler()

    with profiler.track("1_load_and_feature_engineering"):
        raw_df = spark.read.parquet(str(data_path))
        if "target_risk_delta" not in raw_df.columns:
            raw_df = raw_df.withColumn(
                "target_risk_delta",
                F.round(F.col("target_risk_score") - F.col("risk_score"), 2),
            )
        featured_df = add_temporal_and_lag_features(raw_df).cache()
        total_rows = featured_df.count()
        logger.info("Loaded processed dataset and engineered features: rows=%d", total_rows)

    with profiler.track("2_temporal_split"):
        train_raw, val_raw, test_raw = temporal_train_val_test_split(featured_df)
        train_df = (add_class_weights(train_raw) if task == "classification" else train_raw).cache()
        val_df = val_raw.cache()
        test_df = test_raw.cache()
        train_count, val_count, test_count = train_df.count(), val_df.count(), test_df.count()
        logger.info(
            "Temporal split -> train=%d, val=%d, test=%d (strict chronological hold-out)",
            train_count,
            val_count,
            test_count,
        )

    candidates = _build_candidates(task=task, target_mode=effective_target_mode, tune=tune)

    # Fit preprocessing pipeline once on train_df for leak-free chronological grid search
    val_results: List[Dict[str, Any]] = [
        _evaluate_persistence_baseline(val_df, task=task, target_mode=effective_target_mode)
    ]
    selected_params: Dict[str, Optional[Dict[Any, Any]]] = {}
    val_winner_name: Optional[str] = None
    val_winner_metrics: Optional[Dict[str, Any]] = None

    with profiler.track("3_chronological_validation_tuning"):
        feat_prep_model = Pipeline(stages=build_feature_pipeline_stages()).fit(train_df)
        train_feat_df = feat_prep_model.transform(train_df).cache()
        val_feat_df = feat_prep_model.transform(val_df).cache()
        _ = train_feat_df.count(), val_feat_df.count()

        for model_name, estimator, grid in candidates:
            best_pm, val_record = _tune_and_validate_candidate(
                name=model_name,
                estimator=estimator,
                param_grid=grid,
                train_feat_df=train_feat_df,
                val_feat_df=val_feat_df,
                train_raw_df=train_df,
                task=task,
                target_mode=effective_target_mode,
                tune=tune,
                use_cv=use_cv,
            )
            selected_params[model_name] = best_pm
            val_results.append(val_record)
            logger.info("[%s Validation Metrics] %s", model_name, val_record)

            if val_winner_metrics is None or _selection_score(val_record, task) > _selection_score(
                val_winner_metrics, task
            ):
                val_winner_metrics = val_record
                val_winner_name = model_name

        train_feat_df.unpersist()
        val_feat_df.unpersist()

    assert val_winner_name is not None
    logger.info(
        "Selected best model strictly from validation set: %s (val_metrics=%s)",
        val_winner_name,
        val_winner_metrics,
    )

    # Final refit on train + val using validation-selected hyperparameters, then evaluate ONCE on test
    train_val_base = train_raw.unionByName(val_raw).coalesce(8)
    train_val_df = (
        add_class_weights(train_val_base) if task == "classification" else train_val_base
    ).cache()
    _ = train_val_df.count()
    train_df.unpersist()
    val_df.unpersist()
    featured_df.unpersist()

    test_results: List[Dict[str, Any]] = [
        _evaluate_persistence_baseline(test_df, task=task, target_mode=effective_target_mode)
    ]
    logger.info("[PersistenceBaseline Test Metrics] %s", test_results[0])

    final_prep_model = Pipeline(stages=build_feature_pipeline_stages()).fit(train_val_df)
    train_val_feat_df = final_prep_model.transform(train_val_df).cache()
    test_feat_df = final_prep_model.transform(test_df).cache()
    _ = train_val_feat_df.count(), test_feat_df.count()
    train_val_df.unpersist()

    best_model: Optional[PipelineModel] = None
    best_test_entry: Optional[Dict[str, Any]] = None
    best_test_preds: Optional[DataFrame] = None

    for model_name, estimator, _ in candidates:
        with profiler.track(f"4_final_fit_test_{model_name}"):
            pm = selected_params.get(model_name)
            fitted_est = estimator.fit(train_val_feat_df, pm) if pm else estimator.fit(train_val_feat_df)
            preds = fitted_est.transform(test_feat_df)
            metrics = (
                _evaluate_classification(preds)
                if task == "classification"
                else _evaluate_regression(preds, target_mode=effective_target_mode)
            )
            record = {"model_name": model_name, **metrics}
            test_results.append(record)
            logger.info("[%s Test Metrics] %s", model_name, record)

            if model_name == val_winner_name:
                best_model = PipelineModel(stages=[*final_prep_model.stages, fitted_est])
                best_test_entry = record
                best_test_preds = preds

    train_val_feat_df.unpersist()
    assert best_model is not None and best_test_entry is not None and best_test_preds is not None

    feature_names = extract_feature_names(best_model)
    importances = _extract_feature_importances(best_model, feature_names)

    test_start_row = test_df.agg(
        F.date_format(F.min("timestamp_hour"), "yyyy-MM-dd HH:mm:ss").alias("min_ts")
    ).collect()[0]
    test_start_iso = str(test_start_row["min_ts"]) if test_start_row["min_ts"] is not None else None

    with profiler.track("5_save_best_model"):
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        best_model.write().overwrite().save(str(model_output_path))
        metadata = {
            "task": task,
            "target_mode": effective_target_mode,
            "selection_basis": "validation",
            "best_model": val_winner_name,
            "test_start_timestamp": test_start_iso,
            "val_results": val_results,
            "model_results": test_results,
            "feature_importances": importances[:25],
            "profiling": profiler.records,
        }
        metadata_path = model_output_path.parent / f"{model_output_path.name}_metadata.json"
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved validation-selected PipelineModel (%s) to %s", val_winner_name, model_output_path)

    saved_charts: List[Path] = []
    if plot:
        with profiler.track("6_generate_charts"):
            if task == "classification":
                plot_df = best_test_preds.select(
                    "region_code",
                    F.date_format("timestamp_hour", "yyyy-MM-dd HH:mm:ss").alias("timestamp_hour"),
                    "risk_score",
                    "risk_level",
                    "target_risk_level",
                    "prediction",
                )
            else:
                plot_df = _attach_regression_derived_cols(
                    best_test_preds, target_mode=effective_target_mode
                ).select(
                    "region_code",
                    F.date_format("timestamp_hour", "yyyy-MM-dd HH:mm:ss").alias("timestamp_hour"),
                    "risk_score",
                    "risk_level",
                    "target_risk_score",
                    "target_risk_level",
                    "predicted_risk_score",
                    "predicted_risk_level",
                    "prediction",
                )
            pred_pdf: pd.DataFrame = plot_df.toPandas()
            saved_charts = generate_all_report_charts(
                pred_df=pred_pdf,
                importances=importances,
                metrics_records=test_results,
                charts_dir=charts_dir,
                task=task,
            )

    test_feat_df.unpersist()
    test_df.unpersist()

    return {
        "task": task,
        "target_mode": effective_target_mode,
        "selection_basis": "validation",
        "best_model": val_winner_name,
        "val_metrics": val_winner_metrics,
        "best_metrics": best_test_entry,
        "val_results": val_results,
        "model_results": test_results,
        "model_path": str(model_output_path),
        "charts": [str(p) for p in saved_charts],
    }


def predict_with_model(
    spark: SparkSession,
    model_path: Path,
    data_path: Path,
    output_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> DataFrame:
    """Load a saved PipelineModel, generate features, run inference, and save predictions."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved PipelineModel not found at '{model_path}'.")

    profiler = StageProfiler()
    with profiler.track("predict_load_and_transform"):
        model = PipelineModel.load(str(model_path))
        meta_path = model_path.parent / f"{model_path.name}_metadata.json"
        task = "classification"
        target_mode = "level"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            task = meta.get("task", "classification")
            target_mode = meta.get("target_mode", "delta" if task == "regression" else "level")

        raw_df = spark.read.parquet(str(data_path))
        featured_df = add_temporal_and_lag_features(raw_df)
        preds = model.transform(featured_df)

        label_map = F.create_map(*chain.from_iterable((F.lit(k), F.lit(v)) for k, v in RISK_LEVEL_LABELS.items()))
        if task == "regression":
            preds = _attach_regression_derived_cols(preds, target_mode=target_mode).withColumn(
                "predicted_risk_label",
                F.coalesce(label_map[F.col("predicted_risk_level")], F.lit("기타")),
            )
        else:
            preds = preds.withColumn(
                "predicted_risk_label",
                F.coalesce(label_map[F.col("prediction").cast("int")], F.lit("기타")),
            )

        keep_cols = [
            c
            for c in (
                "region_code",
                "sido_name",
                "timestamp_hour",
                "pm10",
                "pm25",
                "o3",
                "t1h",
                "reh",
                "risk_score",
                "risk_level",
                "target_risk_score",
                "target_risk_level",
                "target_risk_delta",
                "prediction",
                "predicted_risk_delta",
                "predicted_risk_score",
                "predicted_risk_level",
                "predicted_risk_label",
            )
            if c in preds.columns
        ]
        result_df = preds.select(*keep_cols).cache()
        row_count = result_df.count()

    with profiler.track("predict_save_output"):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".csv":
            (
                result_df.withColumn("timestamp_hour", F.date_format("timestamp_hour", "yyyy-MM-dd HH:mm:ss"))
                .coalesce(1)
                .write.mode("overwrite")
                .option("header", "true")
                .csv(str(output_path))
            )
        else:
            (
                result_df.withColumn("timestamp_hour", F.col("timestamp_hour").cast("timestamp_ntz"))
                .write.mode("overwrite")
                .parquet(str(output_path))
            )

    logger.info("Saved %d prediction rows to '%s'.", row_count, output_path)
    return result_df
