"""Korea Meteorological Administration (KMA) Ultra-Short-Term Live API client."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import xmltodict

from config.settings import (
    DEFAULT_REGIONS,
    KMA_ASOS_HOURLY_URL,
    KMA_ULTRA_SRT_FCST_URL,
    KMA_ULTRA_SRT_NCST_URL,
    MISSING_VALUE_TOKENS,
    get_region_info,
    load_api_key,
)
from src.ingestion import (
    build_mock_timestamps,
    generate_synoptic_series,
    parse_numeric_value,
    redact_sensitive_text,
    request_with_backoff,
    save_jsonl_by_date,
)

logger = logging.getLogger(__name__)

# Categories provided by KMA getUltraSrtNcst (pressure is NOT provided by this endpoint)
KMA_CATEGORIES = ("T1H", "REH", "RN1", "VEC", "WSD", "PTY")


def get_latest_kma_base_datetime(now: Optional[datetime] = None) -> Tuple[str, str]:
    """Compute the latest safe (base_date, base_time) for KMA getUltraSrtNcst.

    KMA ultra-short-term live data is published around ~40 minutes past each hour.
    """
    ref = now or datetime.now()
    if ref.minute < 40:
        ref = ref - timedelta(hours=1)
    ref = ref.replace(minute=0, second=0, microsecond=0)
    return ref.strftime("%Y%m%d"), ref.strftime("%H00")


def get_latest_kma_fcst_base_datetime(now: Optional[datetime] = None) -> Tuple[str, str]:
    """Compute the latest safe (base_date, base_time) for KMA getUltraSrtFcst.

    KMA ultra-short-term forecast is generated at :30 and published around :45.
    """
    ref = now or datetime.now()
    if ref.minute < 45:
        ref = ref - timedelta(hours=1)
    ref = ref.replace(minute=30, second=0, microsecond=0)
    return ref.strftime("%Y%m%d"), ref.strftime("%H%M")


def _clean_kma_value(raw: Any) -> Optional[float]:
    val = parse_numeric_value(raw)
    if val is None:
        return None
    # KMA uses <= -900 or >= 900 as missing sensor sentinels
    if val <= -900.0 or val >= 900.0:
        return None
    return val


def parse_kma_fcst_value(category: str, raw: Any) -> Optional[float]:
    """Parse KMA forecast value strings (including '강수없음', '1mm 미만', '30.0~50.0mm')."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text in MISSING_VALUE_TOKENS:
        return None
    if text in ("강수없음", "적설없음"):
        return 0.0
    if "미만" in text:
        return 0.5
    if "이상" in text:
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        return float(nums[0]) + 5.0 if nums else 55.0
    if "~" in text:
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        if len(nums) >= 2:
            return round((float(nums[0]) + float(nums[1])) / 2.0, 2)

    cleaned = re.sub(r"(mm|cm)$", "", text, flags=re.IGNORECASE).strip()
    return _clean_kma_value(cleaned)


def _extract_kma_items_with_total(
    content: str,
    content_type: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    stripped = content.lstrip()
    is_xml = (content_type and "xml" in content_type.lower()) or stripped.startswith("<")
    parsed = xmltodict.parse(content) if is_xml else json.loads(content)

    if "OpenAPI_ServiceResponse" in parsed:
        err_hdr = parsed["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
        msg = err_hdr.get("returnAuthMsg") or err_hdr.get("errMsg") or "Service Error"
        code = err_hdr.get("returnReasonCode", "")
        raise RuntimeError(f"KMA gateway error (code={code}): {msg}")

    response = parsed.get("response", {})
    header = response.get("header", {})
    result_code = str(header.get("resultCode", ""))
    if result_code == "03":
        return [], 0
    if result_code != "00":
        result_msg = header.get("resultMsg", "Unknown error")
        raise RuntimeError(f"KMA API error (code={result_code}): {result_msg}")

    body = response.get("body", {}) or {}
    total_count = int(body.get("totalCount") or 0)
    items_container = body.get("items", {})
    items = items_container.get("item", []) if isinstance(items_container, dict) else items_container
    if items is None:
        return [], total_count
    if isinstance(items, dict):
        return [items], total_count
    return list(items), total_count


def _extract_kma_items(content: str, content_type: Optional[str] = None) -> List[Dict[str, Any]]:
    items, _ = _extract_kma_items_with_total(content, content_type=content_type)
    return items


def parse_kma_asos_response(
    content: str,
    content_type: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Parse KMA ASOS hourly (`getWthrDataList`) JSON/XML response into (items, totalCount)."""
    return _extract_kma_items_with_total(content, content_type=content_type)


def parse_kma_response(
    content: str,
    content_type: Optional[str] = None,
) -> Dict[str, Optional[float]]:
    """Parse KMA getUltraSrtNcst JSON or XML response into category -> float mapping."""
    items = _extract_kma_items(content, content_type=content_type)
    metrics: Dict[str, Optional[float]] = {cat: None for cat in KMA_CATEGORIES}
    for item in items:
        cat = str(item.get("category", "")).strip().upper()
        if cat in metrics:
            metrics[cat] = _clean_kma_value(item.get("obsrValue"))
    return metrics


def parse_kma_fcst_response(
    content: str,
    target_dt: Optional[datetime] = None,
    content_type: Optional[str] = None,
) -> Dict[str, Optional[float]]:
    """Parse KMA getUltraSrtFcst JSON/XML and select the slice closest to `target_dt`."""
    items = _extract_kma_items(content, content_type=content_type)
    by_dt: Dict[datetime, Dict[str, Optional[float]]] = {}
    for item in items:
        fcst_date = str(item.get("fcstDate", "")).strip()
        fcst_time = str(item.get("fcstTime", "")).strip()
        cat = str(item.get("category", "")).strip().upper()
        if not fcst_date or not fcst_time or cat not in KMA_CATEGORIES:
            continue
        try:
            dt = datetime.strptime(f"{fcst_date}{fcst_time}", "%Y%m%d%H%M")
        except ValueError:
            continue
        bucket = by_dt.setdefault(dt, {c: None for c in KMA_CATEGORIES})
        bucket[cat] = parse_kma_fcst_value(cat, item.get("fcstValue"))

    if not by_dt:
        return {c: None for c in KMA_CATEGORIES}

    if target_dt is None:
        chosen_dt = max(by_dt.keys())
    else:
        chosen_dt = min(by_dt.keys(), key=lambda dt: abs((dt - target_dt).total_seconds()))
    return by_dt[chosen_dt]


class KMAWeatherClient:
    """Client for collecting KMA Ultra-Short-Term Live, Forecast, and ASOS historical weather."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = KMA_ULTRA_SRT_NCST_URL,
        fcst_url: str = KMA_ULTRA_SRT_FCST_URL,
        asos_url: str = KMA_ASOS_HOURLY_URL,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.fcst_url = fcst_url
        self.asos_url = asos_url
        self.session = session or requests.Session()

    def _get_api_key(self) -> str:
        if not self.api_key:
            self.api_key = load_api_key()
        return self.api_key

    def fetch_forecast_3h(
        self,
        nx: int,
        ny: int,
        target_dt: datetime,
        data_type: str = "JSON",
    ) -> Dict[str, Optional[float]]:
        """Fetch +3h ultra-short-term weather forecast from KMA getUltraSrtFcst."""
        fcst_date, fcst_time = get_latest_kma_fcst_base_datetime()
        params = {
            "serviceKey": self._get_api_key(),
            "pageNo": "1",
            "numOfRows": "60",
            "dataType": data_type,
            "base_date": fcst_date,
            "base_time": fcst_time,
            "nx": str(nx),
            "ny": str(ny),
        }
        response = request_with_backoff(self.session, self.fcst_url, params=params)
        return parse_kma_fcst_response(
            response.text,
            target_dt=target_dt,
            content_type=response.headers.get("Content-Type"),
        )

    def fetch_region(
        self,
        region: str,
        base_date: Optional[str] = None,
        base_time: Optional[str] = None,
        data_type: str = "JSON",
        fetch_forecast: bool = True,
    ) -> List[Dict[str, Any]]:
        """Fetch ultra-short-term live + 3h forecast weather for one region's grid."""
        info = get_region_info(region)
        if not base_date or not base_time:
            base_date, base_time = get_latest_kma_base_datetime()

        params = {
            "serviceKey": self._get_api_key(),
            "pageNo": "1",
            "numOfRows": "20",
            "dataType": data_type,
            "base_date": base_date,
            "base_time": base_time,
            "nx": str(info["nx"]),
            "ny": str(info["ny"]),
        }
        response = request_with_backoff(self.session, self.base_url, params=params)
        metrics = parse_kma_response(
            response.text,
            content_type=response.headers.get("Content-Type"),
        )

        ncst_dt = datetime.strptime(f"{base_date}{base_time}", "%Y%m%d%H%M")
        fcst_metrics: Dict[str, Optional[float]] = {cat: None for cat in KMA_CATEGORIES}
        if fetch_forecast:
            try:
                fcst_metrics = self.fetch_forecast_3h(
                    nx=int(info["nx"]),
                    ny=int(info["ny"]),
                    target_dt=ncst_dt + timedelta(hours=3),
                    data_type=data_type,
                )
            except Exception as exc:
                logger.warning("KMA forecast fetch failed for region=%s: %s", region, redact_sensitive_text(str(exc)))

        ts_hour = ncst_dt.strftime("%Y-%m-%d %H:%M:%S")
        ingested_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return [
            {
                "source": "kma",
                "region_code": info["region_code"],
                "sido_name": info["sido_name"],
                "nx": int(info["nx"]),
                "ny": int(info["ny"]),
                "base_date": base_date,
                "base_time": base_time,
                "timestamp_hour": ts_hour,
                "t1h": metrics["T1H"],
                "reh": metrics["REH"],
                "rn1": metrics["RN1"],
                "vec": metrics["VEC"],
                "wsd": metrics["WSD"],
                "pty": metrics["PTY"],
                "fcst_t1h_3h": fcst_metrics["T1H"],
                "fcst_reh_3h": fcst_metrics["REH"],
                "fcst_rn1_3h": fcst_metrics["RN1"],
                "fcst_wsd_3h": fcst_metrics["WSD"],
                "fcst_pty_3h": fcst_metrics["PTY"],
                "ingested_at": ingested_at,
            }
        ]

    def fetch_regions(self, regions: Sequence[str]) -> List[Dict[str, Any]]:
        """Fetch latest KMA observations across multiple regions."""
        all_records: List[Dict[str, Any]] = []
        for region in regions:
            logger.info("Fetching KMA API data for region=%s", region)
            all_records.extend(self.fetch_region(region))
        return all_records

    def fetch_region_history(
        self,
        region: str,
        days: int = 30,
        end_date: Optional[datetime] = None,
        data_type: str = "JSON",
    ) -> List[Dict[str, Any]]:
        """Fetch historical hourly ASOS weather observations via getWthrDataList."""
        info = get_region_info(region)
        stn_id = info.get("asos_stn_id")
        if stn_id is None:
            raise ValueError(f"No ASOS station ID configured for region '{region}'.")

        # ASOS hourly archive is finalized through D-1 23:00
        end_dt = (end_date or datetime.now()) - timedelta(days=1)
        start_dt = end_dt - timedelta(days=max(1, days) - 1)
        start_str = start_dt.strftime("%Y%m%d")
        end_str = end_dt.strftime("%Y%m%d")

        records: List[Dict[str, Any]] = []
        ingested_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        num_of_rows = 999

        for page_no in range(1, 10):
            params = {
                "ServiceKey": self._get_api_key(),
                "pageNo": str(page_no),
                "numOfRows": str(num_of_rows),
                "dataType": data_type,
                "dataCd": "ASOS",
                "dateCd": "HR",
                "startDt": start_str,
                "startHh": "00",
                "endDt": end_str,
                "endHh": "23",
                "stnIds": str(stn_id),
            }
            try:
                response = request_with_backoff(self.session, self.asos_url, params=params)
                items, total_count = parse_kma_asos_response(
                    response.text,
                    content_type=response.headers.get("Content-Type"),
                )
            except Exception as exc:
                err_msg = str(exc)
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403) or any(
                    tok in err_msg.upper()
                    for tok in ("SERVICE_KEY_IS_NOT_REGISTERED", "ACCESS", "UNAUTHORIZED", "401", "403")
                ):
                    raise RuntimeError(
                        "KMA ASOS hourly API authorization failed. Please apply for "
                        "'기상청_지상(종관, ASOS) 시간자료 조회서비스' at "
                        "https://www.data.go.kr/data/15057210/openapi.do using your "
                        f"data.go.kr Decoding API key. Original error: {redact_sensitive_text(str(exc))}"
                    ) from exc
                raise

            if not items:
                break

            for item in items:
                tm_raw = str(item.get("tm", "")).strip()
                if not tm_raw:
                    continue
                try:
                    dt = datetime.strptime(tm_raw[:16], "%Y-%m-%d %H:%M")
                except ValueError:
                    continue

                t1h = _clean_kma_value(item.get("ta"))
                reh = _clean_kma_value(item.get("hm"))
                raw_rn = item.get("rn")
                if raw_rn is None or str(raw_rn).strip() == "":
                    rn1 = 0.0
                else:
                    parsed_rn = _clean_kma_value(raw_rn)
                    rn1 = parsed_rn if parsed_rn is not None else 0.0
                vec = _clean_kma_value(item.get("wd"))
                wsd = _clean_kma_value(item.get("ws"))
                pty = (
                    3.0
                    if (rn1 > 0.0 and t1h is not None and t1h <= 1.0)
                    else (1.0 if rn1 > 0.0 else 0.0)
                )

                records.append(
                    {
                        "source": "kma",
                        "region_code": info["region_code"],
                        "sido_name": info["sido_name"],
                        "nx": int(info["nx"]),
                        "ny": int(info["ny"]),
                        "base_date": dt.strftime("%Y%m%d"),
                        "base_time": dt.strftime("%H00"),
                        "timestamp_hour": dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "t1h": t1h,
                        "reh": reh,
                        "rn1": rn1,
                        "vec": vec,
                        "wsd": wsd,
                        "pty": pty,
                        "fcst_t1h_3h": None,
                        "fcst_reh_3h": None,
                        "fcst_rn1_3h": None,
                        "fcst_wsd_3h": None,
                        "fcst_pty_3h": None,
                        "ingested_at": ingested_at,
                    }
                )

            if len(records) >= total_count or len(items) < num_of_rows:
                break

        return records

    def fetch_regions_history(
        self,
        regions: Sequence[str],
        days: int = 30,
    ) -> List[Dict[str, Any]]:
        """Fetch historical ASOS hourly weather observations across multiple regions."""
        all_records: List[Dict[str, Any]] = []
        for region in regions:
            logger.info("Fetching KMA ASOS %d-day history for region=%s...", days, region)
            all_records.extend(self.fetch_region_history(region=region, days=days))
        return all_records

    @staticmethod
    def save_records(
        records: Sequence[Dict[str, Any]],
        output_dir: Path,
        hourly_partition: bool = False,
    ) -> List[Path]:
        """Save normalized KMA records to date-partitioned (or hourly) JSONL files."""
        return save_jsonl_by_date(
            records,
            output_dir,
            "kma",
            "kma.jsonl",
            hourly_partition=hourly_partition,
        )

    @staticmethod
    def generate_mock_data(
        regions: Optional[Sequence[str]] = None,
        days: int = 30,
        seed: int = 42,
        end_date: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Generate mock KMA records synchronized with AirKorea mock synoptic episodes."""
        target_regions = list(regions) if regions else list(DEFAULT_REGIONS)
        timestamps = build_mock_timestamps(days=days, end_date=end_date)
        rng = np.random.default_rng(seed + 202)
        ingested_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        records: List[Dict[str, Any]] = []
        for region in target_regions:
            info = get_region_info(region)
            synoptic = generate_synoptic_series(region, timestamps, seed=seed)
            for ts, base in zip(timestamps, synoptic):
                rec: Dict[str, Any] = {
                    "source": "kma",
                    "region_code": info["region_code"],
                    "sido_name": info["sido_name"],
                    "nx": int(info["nx"]),
                    "ny": int(info["ny"]),
                    "base_date": ts.strftime("%Y%m%d"),
                    "base_time": ts.strftime("%H00"),
                    "timestamp_hour": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "t1h": base["t1h"],
                    "reh": base["reh"],
                    "rn1": base["rn1"],
                    "vec": base["vec"],
                    "wsd": base["wsd"],
                    "pty": base["pty"],
                    "fcst_t1h_3h": base["fcst_t1h_3h"],
                    "fcst_reh_3h": base["fcst_reh_3h"],
                    "fcst_rn1_3h": base["fcst_rn1_3h"],
                    "fcst_wsd_3h": base["fcst_wsd_3h"],
                    "fcst_pty_3h": base["fcst_pty_3h"],
                    "ingested_at": ingested_at,
                }
                # Inject ~2% missing values on continuous weather metrics
                for col in ("t1h", "reh", "wsd"):
                    if rng.random() < 0.02:
                        rec[col] = None
                records.append(rec)

        return records
