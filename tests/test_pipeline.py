"""Unit and end-to-end integration tests for ingestion, PySpark ETL, ML, and charts."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest
import requests
from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScalerModel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.ingestion import parse_numeric_value, redact_sensitive_text
from src.ingestion.airkorea_client import (
    AirKoreaClient,
    normalize_airkorea_datetime,
    parse_airkorea_response,
)
from src.ingestion.kma_weather_client import (
    KMAWeatherClient,
    get_latest_kma_base_datetime,
    get_latest_kma_fcst_base_datetime,
    parse_kma_asos_response,
    parse_kma_fcst_response,
    parse_kma_fcst_value,
    parse_kma_response,
)
from src.ml.feature_engineering import (
    CATEGORICAL_FEATURE_COLS,
    NUMERIC_FEATURE_COLS,
    add_temporal_and_lag_features,
    build_feature_pipeline_stages,
    extract_feature_names,
)
from src.ml.train_predict import (
    predict_with_model,
    temporal_train_val_test_split,
    train_and_evaluate,
)
from src.processing.etl_pipeline import (
    compute_risk_and_lead_target,
    impute_missing_distributed,
    run_etl_pipeline,
)
from src.processing.spark_session import create_spark_session


@pytest.fixture(scope="module")
def spark_session() -> Iterator[SparkSession]:
    """Create a module-scoped local SparkSession for fast integration testing."""
    spark = create_spark_session(
        app_name="RespiratoryRiskTestSuite",
        master="local[2]",
        extra_configs={"spark.sql.shuffle.partitions": "2"},
    )
    yield spark
    spark.stop()


def test_airkorea_datetime_and_missing_normalization() -> None:
    """Verify '24:00' rolls over to next day 00:00 and missing tokens map to None."""
    assert normalize_airkorea_datetime("2026-11-10 24:00") == "2026-11-11 00:00:00"
    assert normalize_airkorea_datetime("2026-11-10 14:30") == "2026-11-10 14:00:00"

    for token in ("-", "", "통신장애", "점검", None, "N/A"):
        assert parse_numeric_value(token) is None
    assert parse_numeric_value("42.5") == pytest.approx(42.5)


def test_json_and_xml_response_parsers() -> None:
    """Verify JSON and XML parsers work for both AirKorea and KMA responses."""
    air_json = json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_CODE"},
                "body": {
                    "items": [
                        {
                            "stationName": "종로구",
                            "dataTime": "2026-11-10 24:00",
                            "pm10Value": "52",
                            "pm25Value": "통신장애",
                            "o3Value": "0.031",
                        }
                    ]
                },
            }
        }
    )
    air_items = parse_airkorea_response(air_json, content_type="application/json")
    assert len(air_items) == 1
    assert air_items[0]["stationName"] == "종로구"

    air_xml = """
    <response>
      <header><resultCode>00</resultCode><resultMsg>NORMAL_CODE</resultMsg></header>
      <body>
        <items>
          <item>
            <stationName>강남구</stationName>
            <dataTime>2026-11-10 15:00</dataTime>
            <pm10Value>40</pm10Value>
          </item>
        </items>
      </body>
    </response>
    """
    xml_items = parse_airkorea_response(air_xml, content_type="application/xml")
    assert len(xml_items) == 1
    assert xml_items[0]["stationName"] == "강남구"

    kma_xml = """
    <response>
      <header><resultCode>00</resultCode><resultMsg>NORMAL_SERVICE</resultMsg></header>
      <body>
        <items>
          <item><category>T1H</category><obsrValue>15.4</obsrValue></item>
          <item><category>REH</category><obsrValue>62</obsrValue></item>
          <item><category>WSD</category><obsrValue>-999</obsrValue></item>
        </items>
      </body>
    </response>
    """
    kma_metrics = parse_kma_response(kma_xml, content_type="application/xml")
    assert kma_metrics["T1H"] == pytest.approx(15.4)
    assert kma_metrics["REH"] == pytest.approx(62.0)
    assert kma_metrics["WSD"] is None  # sentinel <= -900 filtered

    b_date, b_time = get_latest_kma_base_datetime(datetime(2026, 11, 10, 14, 20))
    assert (b_date, b_time) == ("20261110", "1300")


def test_kma_forecast_value_and_response_parsers() -> None:
    """Verify KMA getUltraSrtFcst special string parsing and target timestamp selection."""
    assert parse_kma_fcst_value("RN1", "강수없음") == pytest.approx(0.0)
    assert parse_kma_fcst_value("RN1", "1mm 미만") == pytest.approx(0.5)
    assert parse_kma_fcst_value("RN1", "5.2mm") == pytest.approx(5.2)
    assert parse_kma_fcst_value("RN1", "30.0~50.0mm") == pytest.approx(40.0)

    assert get_latest_kma_fcst_base_datetime(datetime(2026, 12, 6, 14, 35)) == ("20261206", "1330")
    assert get_latest_kma_fcst_base_datetime(datetime(2026, 12, 6, 14, 50)) == ("20261206", "1430")

    fcst_json = json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {
                    "items": {
                        "item": [
                            {"fcstDate": "20261206", "fcstTime": "1500", "category": "T1H", "fcstValue": "11"},
                            {"fcstDate": "20261206", "fcstTime": "1700", "category": "T1H", "fcstValue": "8.5"},
                            {"fcstDate": "20261206", "fcstTime": "1700", "category": "REH", "fcstValue": "78"},
                            {"fcstDate": "20261206", "fcstTime": "1700", "category": "RN1", "fcstValue": "1mm 미만"},
                            {"fcstDate": "20261206", "fcstTime": "1700", "category": "WSD", "fcstValue": "4.2"},
                            {"fcstDate": "20261206", "fcstTime": "1700", "category": "PTY", "fcstValue": "1"},
                        ]
                    }
                },
            }
        }
    )
    parsed = parse_kma_fcst_response(fcst_json, target_dt=datetime(2026, 12, 6, 17, 0))
    assert parsed["T1H"] == pytest.approx(8.5)
    assert parsed["REH"] == pytest.approx(78.0)
    assert parsed["RN1"] == pytest.approx(0.5)
    assert parsed["WSD"] == pytest.approx(4.2)
    assert parsed["PTY"] == pytest.approx(1.0)


def test_kma_asos_parser_and_history_clients() -> None:
    """Verify AirKorea station history and KMA ASOS historical response parsing."""
    asos_json = json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {
                    "totalCount": 2,
                    "items": {
                        "item": [
                            {"tm": "2026-12-05 14:00", "ta": "8.2", "hm": "55", "rn": "", "wd": "270", "ws": "3.1"},
                            {"tm": "2026-12-05 15:00", "ta": "0.5", "hm": "92", "rn": "2.5", "wd": "310", "ws": "4.8"},
                        ]
                    },
                },
            }
        }
    )
    items, total = parse_kma_asos_response(asos_json, content_type="application/json")
    assert total == 2 and len(items) == 2

    kma_resp = MagicMock(spec=requests.Response)
    kma_resp.status_code = 200
    kma_resp.headers = {"Content-Type": "application/json"}
    kma_resp.text = asos_json
    kma_resp.raise_for_status.return_value = None

    kma_session = MagicMock(spec=requests.Session)
    kma_session.get.return_value = kma_resp
    kma_client = KMAWeatherClient(api_key="dummy-key", session=kma_session)
    kma_hist = kma_client.fetch_region_history("서울", days=5, end_date=datetime(2026, 12, 6, 12, 0))
    assert len(kma_hist) == 2
    assert kma_hist[0]["rn1"] == pytest.approx(0.0) and kma_hist[0]["pty"] == pytest.approx(0.0)
    assert kma_hist[1]["rn1"] == pytest.approx(2.5) and kma_hist[1]["pty"] == pytest.approx(3.0)
    assert kma_hist[0]["fcst_t1h_3h"] is None

    air_hist_json = json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_CODE"},
                "body": {
                    "totalCount": 1,
                    "items": [
                        {
                            "dataTime": "2026-12-05 24:00",
                            "pm10Value": "42",
                            "pm25Value": "21",
                            "o3Value": "0.031",
                            "no2Value": "0.024",
                            "coValue": "0.5",
                            "so2Value": "0.003",
                        }
                    ],
                },
            }
        }
    )
    air_resp = MagicMock(spec=requests.Response)
    air_resp.status_code = 200
    air_resp.headers = {"Content-Type": "application/json"}
    air_resp.text = air_hist_json
    air_resp.raise_for_status.return_value = None

    air_session = MagicMock(spec=requests.Session)
    air_session.get.return_value = air_resp
    air_client = AirKoreaClient(api_key="dummy-key", session=air_session)
    air_hist = air_client.fetch_station_history("종로구", region="서울", data_term="MONTH")
    assert len(air_hist) == 1
    assert air_hist[0]["station_name"] == "종로구"
    assert air_hist[0]["timestamp_hour"] == "2026-12-06 00:00:00"


def test_exponential_backoff_retry() -> None:
    """Verify transient HTTP 429/500 errors trigger exponential backoff retries."""
    fail_resp = MagicMock(spec=requests.Response)
    fail_resp.status_code = 429

    ok_resp = MagicMock(spec=requests.Response)
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "application/json"}
    ok_resp.text = json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_CODE"},
                "body": {
                    "items": [
                        {
                            "stationName": "종로구",
                            "dataTime": "2026-11-10 12:00",
                            "pm10Value": "35",
                            "pm25Value": "18",
                            "o3Value": "0.03",
                            "no2Value": "0.02",
                            "coValue": "0.4",
                            "so2Value": "0.003",
                        }
                    ]
                },
            }
        }
    )
    ok_resp.raise_for_status.return_value = None

    mock_session = MagicMock(spec=requests.Session)
    mock_session.get.side_effect = [fail_resp, ok_resp]

    client = AirKoreaClient(api_key="dummy-decoding-key", session=mock_session)
    with patch("src.ingestion.time.sleep") as mock_sleep:
        records = client.fetch_region("서울")

    assert len(records) == 1
    assert records[0]["pm10"] == pytest.approx(35.0)
    mock_sleep.assert_called_once_with(1.0)


def test_distributed_etl_and_lead_target_no_leakage(
    spark_session: SparkSession,
    tmp_path: Path,
) -> None:
    """Verify mock ingestion -> Spark ETL aggregation, imputation, and lead(horizon) target."""
    regions = ["서울", "부산"]
    end_dt = datetime(2026, 11, 20, 23, 0, 0)

    air_records = AirKoreaClient.generate_mock_data(regions=regions, days=5, seed=7, end_date=end_dt)
    kma_records = KMAWeatherClient.generate_mock_data(regions=regions, days=5, seed=7, end_date=end_dt)

    raw_dir = tmp_path / "raw"
    AirKoreaClient.save_records(air_records, raw_dir)
    KMAWeatherClient.save_records(kma_records, raw_dir)

    out_parquet = tmp_path / "processed" / "merged.parquet"
    horizon = 3
    etl_df = run_etl_pipeline(
        spark=spark_session,
        input_dir=raw_dir,
        output_path=out_parquet,
        horizon=horizon,
        benchmark_cache=False,
    )

    # 2 regions * (120 hours - 3 horizon tail hours) = 234 rows
    assert etl_df.count() == 234
    assert out_parquet.exists()

    # Ensure zero nulls in imputed columns & lead target
    null_pm25 = etl_df.filter(F.col("pm25").isNull()).count()
    null_target = etl_df.filter(F.col("target_risk_level").isNull()).count()
    assert null_pm25 == 0
    assert null_target == 0

    # Verify target_risk_score at t equals risk_score at t + 3h for SEOUL
    seoul_rows = (
        etl_df.filter(F.col("region_code") == "SEOUL")
        .orderBy("timestamp_hour")
        .select("risk_score", "target_risk_score")
        .collect()
    )
    assert seoul_rows[0]["target_risk_score"] == pytest.approx(seoul_rows[horizon]["risk_score"])
    etl_df.unpersist()

    pdf = pd.read_parquet(out_parquet)
    assert pd.Timestamp(pdf["timestamp_hour"].max()) == pd.Timestamp("2026-11-20 20:00:00")


def test_end_to_end_ml_train_predict_and_charts(
    spark_session: SparkSession,
    tmp_path: Path,
) -> None:
    """Verify feature engineering, classification/regression training, inference, and PNG charts."""
    regions = ["서울", "부산"]
    end_dt = datetime(2026, 11, 30, 23, 0, 0)

    air_records = AirKoreaClient.generate_mock_data(regions=regions, days=10, seed=42, end_date=end_dt)
    kma_records = KMAWeatherClient.generate_mock_data(regions=regions, days=10, seed=42, end_date=end_dt)

    raw_dir = tmp_path / "raw"
    AirKoreaClient.save_records(air_records, raw_dir)
    KMAWeatherClient.save_records(kma_records, raw_dir)

    processed_path = tmp_path / "processed" / "merged.parquet"
    etl_df = run_etl_pipeline(
        spark=spark_session,
        input_dir=raw_dir,
        output_path=processed_path,
        horizon=3,
        benchmark_cache=False,
    )
    featured_df = add_temporal_and_lag_features(etl_df)
    for col in ("upwind_pm25_diff_local", "fcst_wsd_delta", "fcst_washout_interaction"):
        assert col in featured_df.columns
        assert featured_df.filter(F.col(col).isNull()).count() == 0
    train_df, val_df, test_df = temporal_train_val_test_split(featured_df)

    max_train_ts = train_df.agg(F.max("timestamp_hour")).collect()[0][0]
    min_test_ts = test_df.agg(F.min("timestamp_hour")).collect()[0][0]
    assert max_train_ts < min_test_ts
    etl_df.unpersist()

    model_dir = tmp_path / "models" / "best_clf"
    charts_dir = tmp_path / "charts"
    clf_summary = train_and_evaluate(
        spark=spark_session,
        data_path=processed_path,
        task="classification",
        tune=False,
        model_output_path=model_dir,
        plot=True,
        charts_dir=charts_dir,
    )
    assert Path(clf_summary["model_path"]).exists()
    for spurious in ("day_of_week", "is_weekend", "hour"):
        assert spurious not in NUMERIC_FEATURE_COLS
    assert "season" not in CATEGORICAL_FEATURE_COLS
    assert clf_summary["selection_basis"] == "validation"
    assert any(r["model_name"] == "PersistenceBaseline" for r in clf_summary["val_results"])
    assert any(r["model_name"] == "PersistenceBaseline" for r in clf_summary["model_results"])
    assert "macro_f1" in clf_summary["best_metrics"]
    assert "high_risk_recall" in clf_summary["best_metrics"]
    assert len(clf_summary["charts"]) == 4
    for chart_path in clf_summary["charts"]:
        assert Path(chart_path).exists() and Path(chart_path).stat().st_size > 0

    pred_out = tmp_path / "predictions" / "preds.parquet"
    pred_df = predict_with_model(
        spark=spark_session,
        model_path=model_dir,
        data_path=processed_path,
        output_path=pred_out,
    )
    assert pred_out.exists()
    assert pred_df.count() > 0
    assert "prediction" in pred_df.columns
    assert "predicted_risk_label" in pred_df.columns
    pred_df.unpersist()

    reg_model_dir = tmp_path / "models" / "best_reg"
    reg_charts_dir = tmp_path / "reg_charts"
    reg_summary = train_and_evaluate(
        spark=spark_session,
        data_path=processed_path,
        task="regression",
        target_mode="delta",
        tune=True,
        model_output_path=reg_model_dir,
        plot=True,
        charts_dir=reg_charts_dir,
    )
    assert reg_summary["target_mode"] == "delta"
    assert reg_summary["selection_basis"] == "validation"
    assert any(r["model_name"] == "PersistenceBaseline" for r in reg_summary["model_results"])
    assert "rmse" in reg_summary["best_metrics"]
    assert "delta_r2" in reg_summary["best_metrics"]
    assert "derived_accuracy" in reg_summary["best_metrics"]
    assert len(reg_summary["charts"]) == 4

    reg_pred_out = tmp_path / "predictions" / "reg_preds.parquet"
    reg_pred_df = predict_with_model(
        spark=spark_session,
        model_path=reg_model_dir,
        data_path=processed_path,
        output_path=reg_pred_out,
    )
    for col in ("predicted_risk_delta", "predicted_risk_score", "predicted_risk_level", "predicted_risk_label"):
        assert col in reg_pred_df.columns
    reg_pred_df.unpersist()

    reg_pdf = pd.read_parquet(reg_pred_out)
    assert pd.Timestamp(reg_pdf["timestamp_hour"].max()) == pd.Timestamp("2026-11-30 20:00:00")
    reg_meta = json.loads((reg_model_dir.parent / f"{reg_model_dir.name}_metadata.json").read_text(encoding="utf-8"))
    test_start_ts = pd.Timestamp(reg_meta["test_start_timestamp"])
    assert (pd.to_datetime(reg_pdf["timestamp_hour"]) == test_start_ts).any()
    assert int((pd.to_datetime(reg_pdf["timestamp_hour"]) >= test_start_ts).sum()) > 0


def test_hourly_api_save_and_live_inference_lag_etl(
    spark_session: SparkSession,
    tmp_path: Path,
) -> None:
    """Verify hourly partitioning avoids overwrites and live inference ETL handles 1h KMA lag."""
    raw_dir = tmp_path / "live_raw"

    rec_14 = [
        {
            "source": "airkorea",
            "region_code": "SEOUL",
            "sido_name": "서울",
            "station_name": "중구",
            "raw_data_time": "2026-12-06 14:00",
            "timestamp_hour": "2026-12-06 14:00:00",
            "pm10": 45.0,
            "pm25": 25.0,
            "o3": 0.03,
            "no2": 0.02,
            "co": 0.4,
            "so2": 0.003,
            "ingested_at": "2026-12-06 14:15:00",
        }
    ]
    rec_15 = [
        {
            "source": "airkorea",
            "region_code": "SEOUL",
            "sido_name": "서울",
            "station_name": "중구",
            "raw_data_time": "2026-12-06 15:00",
            "timestamp_hour": "2026-12-06 15:00:00",
            "pm10": 68.0,
            "pm25": 38.0,
            "o3": 0.035,
            "no2": 0.025,
            "co": 0.5,
            "so2": 0.004,
            "ingested_at": "2026-12-06 15:15:00",
        }
    ]
    kma_14 = [
        {
            "source": "kma",
            "region_code": "SEOUL",
            "sido_name": "서울",
            "nx": 60,
            "ny": 127,
            "base_date": "20261206",
            "base_time": "1400",
            "timestamp_hour": "2026-12-06 14:00:00",
            "t1h": 12.1,
            "reh": 62.0,
            "rn1": 0.0,
            "vec": 63.0,
            "wsd": 3.5,
            "pty": 0.0,
            "ingested_at": "2026-12-06 15:15:00",
        }
    ]

    p14 = AirKoreaClient.save_records(rec_14, raw_dir, hourly_partition=True)
    p15 = AirKoreaClient.save_records(rec_15, raw_dir, hourly_partition=True)
    pkma = KMAWeatherClient.save_records(kma_14, raw_dir, hourly_partition=True)

    assert p14[0].name == "airkorea_14.jsonl" and p14[0].exists()
    assert p15[0].name == "airkorea_15.jsonl" and p15[0].exists()
    assert pkma[0].name == "kma_14.jsonl" and pkma[0].exists()

    live_parquet = tmp_path / "live_processed" / "live.parquet"
    live_df = run_etl_pipeline(
        spark=spark_session,
        input_dir=raw_dir,
        output_path=live_parquet,
        horizon=3,
        benchmark_cache=False,
        require_lead_target=False,
    )
    # Both 14:00 (exact KMA) and 15:00 (1h lagged KMA) rows are preserved without lead target
    assert live_df.count() == 2
    assert live_df.filter(F.col("target_risk_level").isNull()).count() == 2
    live_df.unpersist()


def test_feature_name_alignment_and_zero_fcst_fallback_noise(
    spark_session: SparkSession,
    tmp_path: Path,
) -> None:
    """Verify OHE feature-name alignment and exact zero fcst_*_delta when fcst_*_3h are absent."""
    regions = ["서울", "부산"]
    end_dt = datetime(2026, 11, 20, 23, 0, 0)
    air_records = AirKoreaClient.generate_mock_data(regions=regions, days=4, seed=11, end_date=end_dt)
    kma_records = KMAWeatherClient.generate_mock_data(regions=regions, days=4, seed=11, end_date=end_dt)
    for rec in kma_records:
        for fc_col in ("fcst_t1h_3h", "fcst_reh_3h", "fcst_rn1_3h", "fcst_wsd_3h", "fcst_pty_3h"):
            rec[fc_col] = None

    raw_dir = tmp_path / "asos_sim_raw"
    AirKoreaClient.save_records(air_records, raw_dir)
    KMAWeatherClient.save_records(kma_records, raw_dir)

    etl_df = run_etl_pipeline(
        spark=spark_session,
        input_dir=raw_dir,
        output_path=tmp_path / "asos_sim_processed" / "merged.parquet",
        horizon=3,
        benchmark_cache=False,
    )
    featured_df = add_temporal_and_lag_features(etl_df).cache()

    for delta_col in (
        "fcst_t1h_delta",
        "fcst_reh_delta",
        "fcst_wsd_delta",
        "fcst_di_delta",
        "fcst_stagnation_delta",
    ):
        max_abs = featured_df.agg(F.max(F.abs(F.col(delta_col)))).collect()[0][0]
        assert max_abs == pytest.approx(0.0, abs=1e-12), f"{delta_col} had non-zero fallback noise: {max_abs}"

    prep_model = Pipeline(stages=build_feature_pipeline_stages()).fit(featured_df)
    names = extract_feature_names(prep_model)
    scaler = next(s for s in prep_model.stages if isinstance(s, StandardScalerModel))
    assert len(names) == len(scaler.mean)

    stats = featured_df.agg(
        F.avg("pm10").alias("pm10_mean"),
        F.avg("fcst_washout_interaction").alias("washout_mean"),
    ).collect()[0]
    assert scaler.mean[names.index("pm10")] == pytest.approx(float(stats["pm10_mean"]), rel=1e-4)
    assert scaler.mean[names.index("fcst_washout_interaction")] == pytest.approx(
        float(stats["washout_mean"]), rel=1e-4, abs=1e-6
    )

    featured_df.unpersist()
    etl_df.unpersist()


def test_wind_aligned_spatial_advection_features(spark_session: SparkSession) -> None:
    """Verify dynamic wind-vector & wind-aligned spatial advection calculations and single-region fallback."""
    rows = [
        {
            "region_code": "INCHEON",
            "timestamp_hour": "2026-12-01 10:00:00",
            "pm10": 100.0,
            "pm25": 80.0,
            "o3": 0.03,
            "no2": 0.02,
            "co": 0.5,
            "so2": 0.004,
            "t1h": 10.0,
            "reh": 60.0,
            "rn1": 0.0,
            "vec": 270.0,
            "wsd": 4.0,
            "pty": 0.0,
            "discomfort_index": 51.0,
            "temp_range_24h": 5.0,
            "risk_score": 60.0,
            "fcst_t1h_3h": 10.0,
            "fcst_reh_3h": 60.0,
            "fcst_rn1_3h": 0.0,
            "fcst_wsd_3h": 4.0,
            "fcst_pty_3h": 0.0,
        },
        {
            "region_code": "SEOUL",
            "timestamp_hour": "2026-12-01 10:00:00",
            "pm10": 35.0,
            "pm25": 20.0,
            "o3": 0.03,
            "no2": 0.02,
            "co": 0.4,
            "so2": 0.003,
            "t1h": 11.0,
            "reh": 55.0,
            "rn1": 0.0,
            "vec": 270.0,
            "wsd": 4.0,
            "pty": 0.0,
            "discomfort_index": 52.0,
            "temp_range_24h": 5.0,
            "risk_score": 20.0,
            "fcst_t1h_3h": 11.0,
            "fcst_reh_3h": 55.0,
            "fcst_rn1_3h": 0.0,
            "fcst_wsd_3h": 4.0,
            "fcst_pty_3h": 0.0,
        },
    ]
    df = spark_session.createDataFrame(rows)
    featured = add_temporal_and_lag_features(df)

    wind_cols = (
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
    )
    for col in wind_cols:
        assert col in featured.columns
        assert featured.filter(F.col(col).isNull()).count() == 0

    seoul_row = featured.filter(F.col("region_code") == "SEOUL").collect()[0]
    assert seoul_row["wind_u"] == pytest.approx(4.0, abs=1e-4)
    assert seoul_row["wind_v"] == pytest.approx(0.0, abs=1e-4)
    assert seoul_row["wind_upwind_pm25"] == pytest.approx(80.0, rel=1e-4)
    assert seoul_row["wind_upwind_pm25_diff"] == pytest.approx(60.0, rel=1e-4)
    assert seoul_row["wind_advection_pm25_flux"] == pytest.approx(240.0, rel=1e-4)

    # Single-region slice fallback should yield zero nulls and zero upwind diff
    single_df = spark_session.createDataFrame([rows[1]])
    single_feat = add_temporal_and_lag_features(single_df)
    for col in wind_cols:
        assert single_feat.filter(F.col(col).isNull()).count() == 0
    single_row = single_feat.collect()[0]
    assert single_row["wind_upwind_pm25_diff"] == pytest.approx(0.0, abs=1e-6)


def test_api_key_redaction_and_deterministic_station_selection(caplog) -> None:
    """Verify API keys are masked in retry logs/errors and configured stations take priority."""
    masked = redact_sensitive_text(
        "Failed URL https://apis.data.go.kr/path?serviceKey=SECRET999&ServiceKey=SECRET888&pageNo=1"
    )
    assert "SECRET999" not in masked and "SECRET888" not in masked
    assert masked.count("***REDACTED***") == 2

    mock_session = MagicMock(spec=requests.Session)
    mock_session.get.side_effect = requests.ConnectionError(
        "HTTPSConnectionPool GET https://apis.data.go.kr/test?serviceKey=TOPSECRET123&pageNo=1"
    )
    client = AirKoreaClient(api_key="TOPSECRET123", session=mock_session)
    with patch("src.ingestion.time.sleep"):
        with pytest.raises(RuntimeError) as exc_info:
            client.fetch_region("서울")

    assert "TOPSECRET123" not in str(exc_info.value)
    assert "***REDACTED***" in str(exc_info.value)
    assert "TOPSECRET123" not in caplog.text

    # Deterministic station discovery prefers configured representative stations
    disc_client = AirKoreaClient(api_key="dummy-key")
    shuffled_live = [
        {"station_name": "한강대로", "pm10": 35.0, "pm25": 20.0},
        {"station_name": "강남구", "pm10": 31.0, "pm25": 18.0},
        {"station_name": "중구", "pm10": 30.0, "pm25": 17.0},
        {"station_name": "종로구", "pm10": 33.0, "pm25": 19.0},
        {"station_name": "마포구", "pm10": 34.0, "pm25": 19.0},
    ]
    selected_stations: list[str] = []

    def fake_fetch_station(station_name: str, region: str, data_term: str = "MONTH"):
        selected_stations.append(station_name)
        return []

    with patch.object(disc_client, "fetch_region", return_value=shuffled_live), patch.object(
        disc_client, "fetch_station_history", side_effect=fake_fetch_station
    ):
        disc_client.fetch_region_history("서울", days=30, stations_per_region=3)

    assert selected_stations == ["종로구", "강남구", "마포구"]
