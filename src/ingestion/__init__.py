"""Data ingestion package for AirKorea and KMA public Open APIs."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import requests

from config.settings import (
    API_BACKOFF_BASE_SECONDS,
    API_MAX_RETRIES,
    API_TIMEOUT_SECONDS,
    MISSING_VALUE_TOKENS,
    get_region_info,
)

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_SENSITIVE_QUERY_RE = re.compile(r"(?i)((?:serviceKey|api_key|apiKey)=)[^&\s\"')]+")


def redact_sensitive_text(text: str) -> str:
    """Mask API keys embedded in URLs or exception messages before logging."""
    return _SENSITIVE_QUERY_RE.sub(r"\1***REDACTED***", text)


def parse_numeric_value(raw: Any) -> Optional[float]:
    """Convert raw API value into float, returning None for missing tokens."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None

    text = str(raw).strip()
    if text in MISSING_VALUE_TOKENS:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def request_with_backoff(
    session: requests.Session,
    url: str,
    params: Dict[str, Any],
    timeout: int = API_TIMEOUT_SECONDS,
    max_retries: int = API_MAX_RETRIES,
    backoff_base: float = API_BACKOFF_BASE_SECONDS,
) -> requests.Response:
    """Execute an HTTP GET request with exponential backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code in RETRYABLE_STATUS_CODES:
                raise requests.HTTPError(
                    f"Retryable HTTP status {response.status_code}",
                    response=response,
                )
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(exc, requests.HTTPError) and status not in RETRYABLE_STATUS_CODES:
                raise
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_sec = backoff_base * (2**attempt)
            logger.warning(
                "API request failed (attempt %d/%d, status=%s): %s. Retrying in %.1fs...",
                attempt + 1,
                max_retries + 1,
                status,
                redact_sensitive_text(str(exc)),
                sleep_sec,
            )
            time.sleep(sleep_sec)

    raise RuntimeError(
        f"Failed API request after {max_retries + 1} attempts: {redact_sensitive_text(str(last_exc))}"
    )


def save_jsonl_by_date(
    records: Sequence[Dict[str, Any]],
    output_dir: Path,
    source_subdir: str,
    filename: str,
    hourly_partition: bool = False,
) -> List[Path]:
    """Write records into date-partitioned (optionally hourly) JSON Lines files."""
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        ts = str(rec.get("timestamp_hour", ""))
        date_key = ts[:10] if len(ts) >= 10 else datetime.now().strftime("%Y-%m-%d")
        hour_key = ts[11:13] if (hourly_partition and len(ts) >= 13) else ""
        grouped[(date_key, hour_key)].append(rec)

    base_path = Path(filename)
    written_paths: List[Path] = []
    for date_key, hour_key in sorted(grouped.keys()):
        target_dir = output_dir / source_subdir / date_key
        target_dir.mkdir(parents=True, exist_ok=True)
        out_name = (
            f"{base_path.stem}_{hour_key}{base_path.suffix}"
            if hour_key
            else filename
        )
        target_file = target_dir / out_name
        with target_file.open("w", encoding="utf-8") as fh:
            for item in grouped[(date_key, hour_key)]:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        written_paths.append(target_file)
    return written_paths


def build_mock_timestamps(days: int, end_date: Optional[datetime] = None) -> List[datetime]:
    """Return an hourly datetime grid covering `days` full days up to `end_date`."""
    if days <= 0:
        raise ValueError("`days` must be a positive integer.")
    anchor = end_date or datetime.now().replace(minute=0, second=0, microsecond=0)
    anchor = anchor.replace(minute=0, second=0, microsecond=0)
    total_hours = days * 24
    start = anchor - timedelta(hours=total_hours - 1)
    return [start + timedelta(hours=idx) for idx in range(total_hours)]


def _build_continental_driver(total_steps: int, seed: int) -> List[Dict[str, float]]:
    """Generate shared westerly synoptic plume and coherent weather fronts."""
    rng = np.random.default_rng(seed + 777)
    plume_state = 0.0
    front_remaining = 0
    front_intensity = 0.0
    drivers: List[Dict[str, float]] = []

    for u in range(total_steps):
        wave = (
            0.78 * math.sin(2.0 * math.pi * u / 113.0)
            + 0.45 * math.cos(2.0 * math.pi * u / 61.0)
        )
        plume_state = 0.91 * plume_state + float(rng.normal(0.0, 0.36))
        plume = max(-2.0, min(2.8, 0.65 * wave + 0.68 * plume_state))

        if front_remaining > 0:
            front_remaining -= 1
            rain_mm = float(np.round(max(0.5, front_intensity + rng.normal(0.0, 1.2)), 1))
            wind_boost = float(np.clip(2.4 + 0.25 * front_intensity + rng.normal(0.0, 0.4), 1.5, 5.5))
        else:
            # Weather fronts are more likely after stagnation breaks
            trigger_prob = 0.045 if plume < 0.4 else 0.015
            if rng.random() < trigger_prob:
                front_remaining = int(rng.integers(2, 5))
                front_intensity = float(rng.uniform(2.0, 9.5))
                rain_mm = float(np.round(front_intensity, 1))
                wind_boost = float(np.clip(2.2 + 0.25 * front_intensity, 1.5, 5.0))
            else:
                rain_mm = 0.0
                wind_boost = 0.0

        drivers.append({"plume": plume, "rain_mm": rain_mm, "wind_boost": wind_boost})
    return drivers


def generate_synoptic_series(
    region: str,
    timestamps: Sequence[datetime],
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Generate physically coupled air-quality, weather, spatial advection, and 3h forecast series."""
    info = get_region_info(region)
    region_code = info["region_code"]
    region_offset = sum(ord(ch) for ch in region_code)
    advection_lag = int(info.get("advection_lag_hours", 1))
    buffer_pre = 8
    horizon = 3

    n = len(timestamps)
    if n == 0:
        return []

    drivers = _build_continental_driver(buffer_pre + n + horizon + 4, seed=seed)
    rng = np.random.default_rng(seed + region_offset * 97)
    fcst_rng = np.random.default_rng(seed + region_offset * 193 + 999)

    extended_ts = list(timestamps) + [
        timestamps[-1] + timedelta(hours=k) for k in range(1, horizon + 1)
    ]

    local_state = 0.0
    raw_series: List[Dict[str, float]] = []

    for idx, ts in enumerate(extended_ts):
        hour = ts.hour
        day_of_year = ts.timetuple().tm_yday
        drv_idx = max(0, buffer_pre + idx - advection_lag)
        drv = drivers[drv_idx]

        seasonal_temp = -8.0 * math.cos(2.0 * math.pi * (day_of_year - 15) / 365.0)
        seasonal_dust = 0.20 * math.cos(2.0 * math.pi * (day_of_year - 20) / 365.0)

        local_state = 0.85 * local_state + float(rng.normal(0.0, 0.24))
        stagnation = max(-2.1, min(2.9, 0.72 * drv["plume"] + 0.32 * local_state + seasonal_dust))

        # Diurnal patterns
        diurnal_temp = 5.5 * math.sin(2.0 * math.pi * (hour - 9) / 24.0)
        diurnal_humidity = -15.0 * math.sin(2.0 * math.pi * (hour - 9) / 24.0)
        rush_hour = 0.30 * (
            math.exp(-((hour - 9) ** 2) / 8.0) + math.exp(-((hour - 20) ** 2) / 10.0)
        )
        afternoon_ozone = max(0.0, math.sin(2.0 * math.pi * (hour - 8) / 24.0))

        # Coupled weather
        base_temp = info["baseline"]["temp"] + seasonal_temp
        temp_c = float(
            np.clip(base_temp + diurnal_temp - 1.2 * stagnation + rng.normal(0.0, 0.9), -15.0, 38.0)
        )
        is_raining = drv["rain_mm"] > 0.0
        rn1 = drv["rain_mm"]
        pty = 3.0 if (is_raining and temp_c <= 1.0) else (1.0 if is_raining else 0.0)

        humidity = float(
            np.clip(
                info["baseline"]["humidity"]
                + diurnal_humidity
                + (18.0 if is_raining else 0.0)
                + 5.0 * math.sin(2.0 * math.pi * idx / 127.0)
                - 3.5 * max(0.0, stagnation)
                + rng.normal(0.0, 3.5),
                16.0,
                98.0,
            )
        )

        wsd = float(
            np.clip(
                3.1 - 1.1 * stagnation + drv["wind_boost"] + abs(rng.normal(0.0, 0.55)),
                0.3,
                13.5,
            )
        )
        vec = float((265.0 + 30.0 * math.sin(idx / 12.0) + rng.normal(0.0, 12.0)) % 360.0)

        # Wet deposition (washout) + wind dispersion
        washout = 0.42 if is_raining else 1.0
        wind_disp = max(0.60, min(1.25, 1.12 - 0.075 * max(0.0, wsd - 2.0)))
        episode_multiplier = math.exp(0.62 * stagnation) * (1.0 + rush_hour) * washout * wind_disp

        pm10 = float(
            np.clip(
                info["baseline"]["pm10"] * episode_multiplier + rng.normal(0.0, 3.2),
                4.0,
                320.0,
            )
        )
        pm25 = float(
            np.clip(
                info["baseline"]["pm25"] * episode_multiplier + rng.normal(0.0, 2.2),
                2.0,
                180.0,
            )
        )
        o3 = float(
            np.clip(
                info["baseline"]["o3"] * (0.75 + 0.95 * afternoon_ozone)
                + 0.012 * max(0.0, stagnation)
                + rng.normal(0.0, 0.003),
                0.005,
                0.15,
            )
        )
        no2 = float(
            np.clip(
                0.022 * (1.0 + 0.6 * rush_hour + 0.35 * max(0.0, stagnation))
                + rng.normal(0.0, 0.0025),
                0.004,
                0.12,
            )
        )
        co = float(
            np.clip(
                0.45 * (1.0 + 0.4 * max(0.0, stagnation)) + rng.normal(0.0, 0.05),
                0.1,
                2.5,
            )
        )
        so2 = float(
            np.clip(
                0.004 * (1.0 + 0.3 * max(0.0, stagnation)) + rng.normal(0.0, 0.0006),
                0.001,
                0.03,
            )
        )

        raw_series.append(
            {
                "pm10": round(pm10, 2),
                "pm25": round(pm25, 2),
                "o3": round(o3, 4),
                "no2": round(no2, 4),
                "co": round(co, 3),
                "so2": round(so2, 4),
                "t1h": round(temp_c, 1),
                "reh": round(humidity, 1),
                "rn1": rn1,
                "vec": round(vec, 1),
                "wsd": round(wsd, 1),
                "pty": pty,
            }
        )

    # Attach noisy 3-hour weather forecasts (only meteorological fields; NO pollutant leakage)
    series: List[Dict[str, float]] = []
    for idx in range(n):
        cur = dict(raw_series[idx])
        fut = raw_series[idx + horizon]
        fcst_t1h = round(float(np.clip(fut["t1h"] + fcst_rng.normal(0.0, 1.1), -15.0, 38.0)), 1)
        fcst_reh = round(float(np.clip(fut["reh"] + fcst_rng.normal(0.0, 4.5), 16.0, 98.0)), 1)
        fcst_wsd = round(float(np.clip(fut["wsd"] + fcst_rng.normal(0.0, 0.55), 0.3, 13.5)), 1)

        if fut["rn1"] > 0.0:
            if fcst_rng.random() < 0.88:
                fcst_rn1 = round(float(max(0.5, fut["rn1"] * fcst_rng.uniform(0.75, 1.25))), 1)
                fcst_pty = fut["pty"]
            else:
                fcst_rn1 = 0.0
                fcst_pty = 0.0
        else:
            if fcst_rng.random() < 0.04:
                fcst_rn1 = 0.5
                fcst_pty = 1.0
            else:
                fcst_rn1 = 0.0
                fcst_pty = 0.0

        cur["fcst_t1h_3h"] = fcst_t1h
        cur["fcst_reh_3h"] = fcst_reh
        cur["fcst_rn1_3h"] = fcst_rn1
        cur["fcst_wsd_3h"] = fcst_wsd
        cur["fcst_pty_3h"] = fcst_pty
        series.append(cur)

    return series


from src.ingestion.airkorea_client import AirKoreaClient  # noqa: E402
from src.ingestion.kma_weather_client import KMAWeatherClient  # noqa: E402

__all__ = [
    "AirKoreaClient",
    "KMAWeatherClient",
    "parse_numeric_value",
    "request_with_backoff",
    "save_jsonl_by_date",
    "build_mock_timestamps",
    "generate_synoptic_series",
]
