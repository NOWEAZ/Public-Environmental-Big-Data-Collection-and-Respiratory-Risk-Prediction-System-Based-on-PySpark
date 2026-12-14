"""AirKorea Open API client and mock data generator."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import xmltodict

from config.settings import (
    AIRKOREA_API_URL,
    AIRKOREA_STATION_HISTORY_URL,
    DEFAULT_REGIONS,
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


def normalize_airkorea_datetime(data_time: str) -> str:
    """Normalize AirKorea `dataTime` (including 'YYYY-MM-DD 24:00') into hourly ISO timestamp."""
    if not data_time or not str(data_time).strip():
        raise ValueError("Empty dataTime value cannot be normalized.")

    text = str(data_time).strip()
    if text.endswith("24:00"):
        date_part = text.split()[0]
        next_day = datetime.strptime(date_part, "%Y-%m-%d") + timedelta(days=1)
        return next_day.strftime("%Y-%m-%d 00:00:00")

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H"):
        try:
            dt = datetime.strptime(text, fmt)
            return dt.replace(minute=0, second=0).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue

    raise ValueError(f"Unsupported AirKorea dataTime format: '{data_time}'")


def parse_airkorea_response_with_total(
    content: str,
    content_type: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Parse AirKorea JSON or XML response payload into (items, totalCount)."""
    stripped = content.lstrip()
    is_xml = (content_type and "xml" in content_type.lower()) or stripped.startswith("<")

    if is_xml:
        parsed = xmltodict.parse(content)
    else:
        parsed = json.loads(content)

    response = parsed.get("response", {})
    header = response.get("header", {})
    result_code = str(header.get("resultCode", ""))
    if result_code == "03":
        return [], 0
    if result_code != "00":
        result_msg = header.get("resultMsg", "Unknown error")
        raise RuntimeError(f"AirKorea API error (code={result_code}): {result_msg}")

    body = response.get("body", {}) or {}
    total_count = int(body.get("totalCount") or 0)
    items_container = body.get("items", [])
    if isinstance(items_container, dict):
        items = items_container.get("item", [])
    else:
        items = items_container

    if items is None:
        return [], total_count
    if isinstance(items, dict):
        return [items], total_count
    return list(items), total_count


def parse_airkorea_response(
    content: str,
    content_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Parse AirKorea JSON or XML response payload into raw item dictionaries."""
    items, _ = parse_airkorea_response_with_total(content, content_type=content_type)
    return items


class AirKoreaClient:
    """Client for collecting AirKorea regional and monthly station observations."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = AIRKOREA_API_URL,
        history_url: str = AIRKOREA_STATION_HISTORY_URL,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.history_url = history_url
        self.session = session or requests.Session()

    def _get_api_key(self) -> str:
        if not self.api_key:
            self.api_key = load_api_key()
        return self.api_key

    @staticmethod
    def _normalize_items(
        raw_items: Sequence[Dict[str, Any]],
        info: Dict[str, Any],
        default_station: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        ingested_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        normalized: List[Dict[str, Any]] = []
        for item in raw_items:
            raw_dt = str(item.get("dataTime", "")).strip()
            if not raw_dt:
                continue
            try:
                ts_hour = normalize_airkorea_datetime(raw_dt)
            except ValueError as exc:
                logger.warning("Skipping AirKorea item with invalid dataTime '%s': %s", raw_dt, exc)
                continue

            normalized.append(
                {
                    "source": "airkorea",
                    "region_code": info["region_code"],
                    "sido_name": info["sido_name"],
                    "station_name": str(item.get("stationName") or default_station or "UNKNOWN").strip(),
                    "raw_data_time": raw_dt,
                    "timestamp_hour": ts_hour,
                    "pm10": parse_numeric_value(item.get("pm10Value")),
                    "pm25": parse_numeric_value(item.get("pm25Value")),
                    "o3": parse_numeric_value(item.get("o3Value")),
                    "no2": parse_numeric_value(item.get("no2Value")),
                    "co": parse_numeric_value(item.get("coValue")),
                    "so2": parse_numeric_value(item.get("so2Value")),
                    "ingested_at": ingested_at,
                }
            )
        return normalized

    def fetch_region(
        self,
        region: str,
        num_of_rows: int = 100,
        return_type: str = "json",
    ) -> List[Dict[str, Any]]:
        """Fetch latest hourly station observations for one Korean sido region."""
        info = get_region_info(region)
        params = {
            "serviceKey": self._get_api_key(),
            "returnType": return_type,
            "numOfRows": str(num_of_rows),
            "pageNo": "1",
            "sidoName": info["sido_name"],
            "ver": "1.3",
        }
        response = request_with_backoff(self.session, self.base_url, params=params)
        raw_items = parse_airkorea_response(
            response.text,
            content_type=response.headers.get("Content-Type"),
        )
        return self._normalize_items(raw_items, info)

    def fetch_regions(self, regions: Sequence[str]) -> List[Dict[str, Any]]:
        """Fetch latest AirKorea observations across multiple regions."""
        all_records: List[Dict[str, Any]] = []
        for region in regions:
            logger.info("Fetching AirKorea API data for region=%s", region)
            all_records.extend(self.fetch_region(region))
        return all_records

    def fetch_station_history(
        self,
        station_name: str,
        region: str,
        data_term: str = "MONTH",
        num_of_rows: int = 1000,
        return_type: str = "json",
    ) -> List[Dict[str, Any]]:
        """Fetch historical hourly measurements for one station via getMsrstnAcctoRltmMesureDnsty."""
        info = get_region_info(region)
        records: List[Dict[str, Any]] = []
        for page_no in range(1, 6):
            params = {
                "serviceKey": self._get_api_key(),
                "returnType": return_type,
                "numOfRows": str(num_of_rows),
                "pageNo": str(page_no),
                "stationName": station_name,
                "dataTerm": data_term,
                "ver": "1.3",
            }
            response = request_with_backoff(self.session, self.history_url, params=params)
            raw_items, total_count = parse_airkorea_response_with_total(
                response.text,
                content_type=response.headers.get("Content-Type"),
            )
            if not raw_items:
                break
            records.extend(self._normalize_items(raw_items, info, default_station=station_name))
            if len(records) >= total_count or len(raw_items) < num_of_rows:
                break
        return records

    def fetch_region_history(
        self,
        region: str,
        days: int = 30,
        stations_per_region: int = 3,
    ) -> List[Dict[str, Any]]:
        """Discover active stations in `region` and fetch historical observations."""
        info = get_region_info(region)
        data_term = "3MONTH" if days > 31 else "MONTH"

        active_stations: List[str] = []
        try:
            live_rows = self.fetch_region(region, num_of_rows=100)
            valid_live = sorted(
                {
                    str(row["station_name"]).strip()
                    for row in live_rows
                    if row.get("station_name")
                    and row.get("pm10") is not None
                    and row.get("pm25") is not None
                }
            )
            valid_set = set(valid_live)
            for preferred in info.get("stations", []):
                if preferred in valid_set and preferred not in active_stations:
                    active_stations.append(preferred)
                    if len(active_stations) >= stations_per_region:
                        break
            for st in valid_live:
                if len(active_stations) >= stations_per_region:
                    break
                if st not in active_stations:
                    active_stations.append(st)
        except Exception as exc:
            logger.warning(
                "Live station discovery failed for %s (%s); using configured defaults.",
                region,
                redact_sensitive_text(str(exc)),
            )

        if not active_stations:
            active_stations = list(info["stations"])[:stations_per_region]

        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        region_records: List[Dict[str, Any]] = []
        for station in active_stations:
            logger.info("Fetching AirKorea %s history for %s (%s)...", data_term, region, station)
            st_rows = self.fetch_station_history(station, region=region, data_term=data_term)
            region_records.extend([r for r in st_rows if r["timestamp_hour"] >= cutoff])
        return region_records

    def fetch_regions_history(
        self,
        regions: Sequence[str],
        days: int = 30,
        stations_per_region: int = 3,
    ) -> List[Dict[str, Any]]:
        """Fetch historical AirKorea observations across multiple regions."""
        all_records: List[Dict[str, Any]] = []
        for region in regions:
            all_records.extend(
                self.fetch_region_history(
                    region=region,
                    days=days,
                    stations_per_region=stations_per_region,
                )
            )
        return all_records

    @staticmethod
    def save_records(
        records: Sequence[Dict[str, Any]],
        output_dir: Path,
        hourly_partition: bool = False,
    ) -> List[Path]:
        """Save normalized AirKorea records to date-partitioned (or hourly) JSONL files."""
        return save_jsonl_by_date(
            records,
            output_dir,
            "airkorea",
            "airkorea.jsonl",
            hourly_partition=hourly_partition,
        )

    @staticmethod
    def generate_mock_data(
        regions: Optional[Sequence[str]] = None,
        days: int = 30,
        seed: int = 42,
        end_date: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Generate multi-station mock AirKorea records with realistic spatiotemporal patterns."""
        target_regions = list(regions) if regions else list(DEFAULT_REGIONS)
        timestamps = build_mock_timestamps(days=days, end_date=end_date)
        rng = np.random.default_rng(seed + 101)
        ingested_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        records: List[Dict[str, Any]] = []
        for region in target_regions:
            info = get_region_info(region)
            synoptic = generate_synoptic_series(region, timestamps, seed=seed)
            stations = info["stations"]

            for ts, base in zip(timestamps, synoptic):
                # Represent midnight using AirKorea's 'YYYY-MM-DD 24:00' convention
                if ts.hour == 0:
                    prev_day = (ts - timedelta(days=1)).strftime("%Y-%m-%d")
                    raw_dt = f"{prev_day} 24:00"
                else:
                    raw_dt = ts.strftime("%Y-%m-%d %H:%M")

                ts_hour = normalize_airkorea_datetime(raw_dt)

                for st_idx, station in enumerate(stations):
                    station_bias = 1.0 + (st_idx - 1) * 0.06
                    rec: Dict[str, Any] = {
                        "source": "airkorea",
                        "region_code": info["region_code"],
                        "sido_name": info["sido_name"],
                        "station_name": station,
                        "raw_data_time": raw_dt,
                        "timestamp_hour": ts_hour,
                        "pm10": round(max(2.0, base["pm10"] * station_bias + float(rng.normal(0.0, 2.0))), 2),
                        "pm25": round(max(1.0, base["pm25"] * station_bias + float(rng.normal(0.0, 1.4))), 2),
                        "o3": round(max(0.002, base["o3"] + float(rng.normal(0.0, 0.0015))), 4),
                        "no2": round(max(0.002, base["no2"] * station_bias + float(rng.normal(0.0, 0.0015))), 4),
                        "co": round(max(0.05, base["co"] + float(rng.normal(0.0, 0.03))), 3),
                        "so2": round(max(0.0005, base["so2"] + float(rng.normal(0.0, 0.0004))), 4),
                        "ingested_at": ingested_at,
                    }
                    # Inject ~2% missing values to verify distributed imputation in ETL
                    for col in ("pm10", "pm25", "o3", "no2", "co", "so2"):
                        if rng.random() < 0.02:
                            rec[col] = None
                    records.append(rec)

        return records
