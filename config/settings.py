"""Global configuration constants and helper utilities for the pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from dotenv import load_dotenv

# ==============================================================================
# Directory & File Path Constants
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = DATA_DIR / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHARTS_DIR: Path = OUTPUTS_DIR / "charts"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"

DEFAULT_PROCESSED_PATH: Path = PROCESSED_DATA_DIR / "merged_env_data.parquet"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "best_respiratory_model"
DEFAULT_PREDICTIONS_PATH: Path = PREDICTIONS_DIR / "predictions.parquet"

# ==============================================================================
# Public Open API Endpoints & Retry Settings
# ==============================================================================
AIRKOREA_API_URL: str = (
    "https://apis.data.go.kr/B552584/ArpltnInforInqireSvc/getCtprvnRltmMesureDnsty"
)
AIRKOREA_STATION_HISTORY_URL: str = (
    "https://apis.data.go.kr/B552584/ArpltnInforInqireSvc/getMsrstnAcctoRltmMesureDnsty"
)
KMA_ULTRA_SRT_NCST_URL: str = (
    "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"
)
KMA_ULTRA_SRT_FCST_URL: str = (
    "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtFcst"
)
KMA_ASOS_HOURLY_URL: str = (
    "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
)

API_TIMEOUT_SECONDS: int = 15
API_MAX_RETRIES: int = 4
API_BACKOFF_BASE_SECONDS: float = 1.0

# ==============================================================================
# Region Mapping (Sido Name -> Code, KMA Grid (nx, ny), Stations, Baselines)
# ==============================================================================
REGION_CONFIG: Dict[str, Dict[str, Any]] = {
    "서울": {
        "region_code": "SEOUL",
        "sido_name": "서울",
        "nx": 60,
        "ny": 127,
        "asos_stn_id": 108,
        "advection_lag_hours": 1,
        "stations": ["종로구", "강남구", "마포구"],
        "baseline": {"pm10": 42.0, "pm25": 24.0, "o3": 0.032, "temp": 14.0, "humidity": 56.0},
    },
    "경기": {
        "region_code": "GYEONGGI",
        "sido_name": "경기",
        "nx": 60,
        "ny": 121,
        "asos_stn_id": 119,
        "advection_lag_hours": 1,
        "stations": ["수원시", "성남시", "고양시"],
        "baseline": {"pm10": 46.0, "pm25": 27.0, "o3": 0.034, "temp": 13.5, "humidity": 58.0},
    },
    "인천": {
        "region_code": "INCHEON",
        "sido_name": "인천",
        "nx": 55,
        "ny": 124,
        "asos_stn_id": 112,
        "advection_lag_hours": 0,
        "stations": ["송도", "부평", "구월동"],
        "baseline": {"pm10": 44.0, "pm25": 25.0, "o3": 0.035, "temp": 13.0, "humidity": 63.0},
    },
    "충북": {
        "region_code": "CHUNGBUK",
        "sido_name": "충북",
        "nx": 69,
        "ny": 107,
        "asos_stn_id": 131,
        "advection_lag_hours": 3,
        "stations": ["청주시", "충주시", "제천시"],
        "baseline": {"pm10": 48.0, "pm25": 29.0, "o3": 0.033, "temp": 12.8, "humidity": 60.0},
    },
    "충남": {
        "region_code": "CHUNGNAM",
        "sido_name": "충남",
        "nx": 68,
        "ny": 100,
        "asos_stn_id": 232,
        "advection_lag_hours": 1,
        "stations": ["천안시", "아산시", "서산시"],
        "baseline": {"pm10": 45.0, "pm25": 26.0, "o3": 0.034, "temp": 13.4, "humidity": 61.0},
    },
    "대전": {
        "region_code": "DAEJEON",
        "sido_name": "대전",
        "nx": 67,
        "ny": 100,
        "asos_stn_id": 133,
        "advection_lag_hours": 2,
        "stations": ["둔산동", "유성구", "노은동"],
        "baseline": {"pm10": 39.0, "pm25": 22.0, "o3": 0.033, "temp": 14.2, "humidity": 59.0},
    },
    "강원": {
        "region_code": "GANGWON",
        "sido_name": "강원",
        "nx": 73,
        "ny": 134,
        "asos_stn_id": 101,
        "advection_lag_hours": 3,
        "stations": ["춘천시", "원주시", "강릉시"],
        "baseline": {"pm10": 34.0, "pm25": 19.0, "o3": 0.036, "temp": 11.5, "humidity": 62.0},
    },
    "전북": {
        "region_code": "JEONBUK",
        "sido_name": "전북",
        "nx": 63,
        "ny": 89,
        "asos_stn_id": 146,
        "advection_lag_hours": 2,
        "stations": ["전주시", "익산시", "군산시"],
        "baseline": {"pm10": 43.0, "pm25": 25.0, "o3": 0.034, "temp": 14.5, "humidity": 62.0},
    },
    "전남": {
        "region_code": "JEONNAM",
        "sido_name": "전남",
        "nx": 51,
        "ny": 67,
        "asos_stn_id": 165,
        "advection_lag_hours": 1,
        "stations": ["목포시", "여수시", "순천시"],
        "baseline": {"pm10": 33.0, "pm25": 18.0, "o3": 0.038, "temp": 15.6, "humidity": 66.0},
    },
    "광주": {
        "region_code": "GWANGJU",
        "sido_name": "광주",
        "nx": 58,
        "ny": 74,
        "asos_stn_id": 156,
        "advection_lag_hours": 2,
        "stations": ["서석동", "농성동", "오선동"],
        "baseline": {"pm10": 38.0, "pm25": 22.0, "o3": 0.035, "temp": 15.2, "humidity": 61.0},
    },
    "경북": {
        "region_code": "GYEONGBUK",
        "sido_name": "경북",
        "nx": 89,
        "ny": 91,
        "asos_stn_id": 138,
        "advection_lag_hours": 4,
        "stations": ["포항시", "구미시", "안동시"],
        "baseline": {"pm10": 40.0, "pm25": 23.0, "o3": 0.035, "temp": 13.8, "humidity": 57.0},
    },
    "경남": {
        "region_code": "GYEONGNAM",
        "sido_name": "경남",
        "nx": 91,
        "ny": 77,
        "asos_stn_id": 155,
        "advection_lag_hours": 4,
        "stations": ["창원시", "김해시", "진주시"],
        "baseline": {"pm10": 36.0, "pm25": 20.0, "o3": 0.037, "temp": 15.5, "humidity": 60.0},
    },
    "대구": {
        "region_code": "DAEGU",
        "sido_name": "대구",
        "nx": 89,
        "ny": 90,
        "asos_stn_id": 143,
        "advection_lag_hours": 4,
        "stations": ["수성구", "달서구", "중구"],
        "baseline": {"pm10": 41.0, "pm25": 23.0, "o3": 0.036, "temp": 15.4, "humidity": 54.0},
    },
    "울산": {
        "region_code": "ULSAN",
        "sido_name": "울산",
        "nx": 102,
        "ny": 84,
        "asos_stn_id": 152,
        "advection_lag_hours": 5,
        "stations": ["신정동", "삼산동", "방어동"],
        "baseline": {"pm10": 37.0, "pm25": 21.0, "o3": 0.037, "temp": 15.7, "humidity": 59.0},
    },
    "부산": {
        "region_code": "BUSAN",
        "sido_name": "부산",
        "nx": 98,
        "ny": 76,
        "asos_stn_id": 159,
        "advection_lag_hours": 5,
        "stations": ["연산동", "해운대구", "사상구"],
        "baseline": {"pm10": 35.0, "pm25": 20.0, "o3": 0.038, "temp": 16.2, "humidity": 64.0},
    },
    "제주": {
        "region_code": "JEJU",
        "sido_name": "제주",
        "nx": 52,
        "ny": 38,
        "asos_stn_id": 184,
        "advection_lag_hours": 0,
        "stations": ["이도동", "연동", "서귀포"],
        "baseline": {"pm10": 29.0, "pm25": 15.0, "o3": 0.041, "temp": 17.0, "humidity": 68.0},
    },
}

DEFAULT_REGIONS: List[str] = ["서울", "경기", "충북", "부산"]
UPWIND_REGION_CODES: Tuple[str, ...] = ("INCHEON", "SEOUL", "GYEONGGI", "CHUNGNAM")

MISSING_VALUE_TOKENS: Set[str] = {
    "-",
    "",
    "통신장애",
    "점검",
    "점검중",
    "교정",
    "동작불량",
    "None",
    "null",
    "NULL",
    "N/A",
}

# ==============================================================================
# Apache Spark Configuration
# ==============================================================================
SPARK_CONFIG: Dict[str, str] = {
    "spark.sql.parquet.compression.codec": "snappy",
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.shuffle.partitions": "8",
    "spark.sql.session.timeZone": "Asia/Seoul",
    "spark.driver.memory": os.getenv("SPARK_DRIVER_MEMORY", "4g"),
}

# ==============================================================================
# Respiratory Risk Index Constants
# ==============================================================================
RISK_LEVEL_THRESHOLDS: Tuple[float, float, float] = (25.0, 50.0, 75.0)
RISK_LEVEL_LABELS: Dict[int, str] = {
    0: "낮음",
    1: "보통",
    2: "높음",
    3: "매우높음",
}
DEFAULT_HORIZON_HOURS: int = 3


def get_region_info(region: str) -> Dict[str, Any]:
    """Return metadata for a region given its Korean sido name or region_code.

    Raises:
        ValueError: If the requested region is not registered in REGION_CONFIG.
    """
    cleaned = region.strip()
    if cleaned in REGION_CONFIG:
        return REGION_CONFIG[cleaned]

    upper = cleaned.upper()
    for info in REGION_CONFIG.values():
        if info["region_code"] == upper:
            return info

    supported = ", ".join(REGION_CONFIG.keys())
    raise ValueError(f"Unsupported region '{region}'. Supported regions: {supported}")


def load_api_key(env_var: str = "DATA_GO_KR_API_KEY") -> str:
    """Load the data.go.kr Decoding API key from environment or .env file.

    Raises:
        ValueError: If the key is missing or still set to the placeholder value.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv(env_var, "").strip()
    if not api_key or api_key == "your_decoding_api_key_here":
        raise ValueError(
            f"'{env_var}' is not configured. Copy .env.example to .env and set your "
            "data.go.kr Decoding API key, or run ingestion with '--mode mock'."
        )
    return api_key
