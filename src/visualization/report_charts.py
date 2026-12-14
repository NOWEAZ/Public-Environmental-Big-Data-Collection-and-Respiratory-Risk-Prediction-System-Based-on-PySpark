"""Spark performance profiling and Korean-font-safe visualization reports."""

from __future__ import annotations

import argparse
import functools
import json
import logging
import sys
import time
import tracemalloc
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from pyspark.sql import DataFrame  # noqa: E402

from config.settings import CHARTS_DIR, DEFAULT_MODEL_PATH, DEFAULT_PREDICTIONS_PATH, RISK_LEVEL_LABELS  # noqa: E402

logger = logging.getLogger(__name__)
F_Type = TypeVar("F_Type", bound=Callable[..., Any])

PREFERRED_KOREAN_FONTS = (
    "Malgun Gothic",
    "NanumGothic",
    "NanumBarunGothic",
    "AppleGothic",
    "Noto Sans CJK KR",
    "Noto Sans KR",
)


class StageProfiler:
    """Measure elapsed wall-clock time and Python heap delta across pipeline stages."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []

    @contextmanager
    def track(self, stage_name: str) -> Iterator[None]:
        """Context manager that logs execution time and peak traced memory for a stage."""
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        start_mem, _ = tracemalloc.get_traced_memory()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            current_mem, peak_mem = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            delta_mb = (current_mem - start_mem) / (1024 * 1024)
            peak_mb = peak_mem / (1024 * 1024)
            self.records.append(
                {
                    "stage": stage_name,
                    "elapsed_sec": round(elapsed, 4),
                    "memory_delta_mb": round(delta_mb, 2),
                    "peak_memory_mb": round(peak_mb, 2),
                }
            )
            logger.info(
                "[StageProfiler] %-30s | elapsed=%.3fs | mem_delta=%+.2fMB | peak=%.2fMB",
                stage_name,
                elapsed,
                delta_mb,
                peak_mb,
            )


def profile_stage(stage_name: str) -> Callable[[F_Type], F_Type]:
    """Decorator to log wall-clock execution time for a pipeline stage function."""

    def decorator(func: F_Type) -> F_Type:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - t0
            logger.info("[StageTimer] %-30s | elapsed=%.3fs", stage_name, elapsed)
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


def benchmark_cache_effect(df: DataFrame, label: str = "dataset") -> Dict[str, float]:
    """Compare Spark Action timing before vs after calling `.cache()`."""
    t0 = time.perf_counter()
    uncached_rows = df.count()
    uncached_sec = time.perf_counter() - t0

    cached_df = df.cache()
    t1 = time.perf_counter()
    _ = cached_df.count()
    warmup_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    cached_rows = cached_df.count()
    cached_repeat_sec = time.perf_counter() - t2

    logger.info(
        "[CacheBenchmark:%s] rows=%d | uncached=%.3fs | warmup=%.3fs | cached_repeat=%.3fs",
        label,
        cached_rows if cached_rows else uncached_rows,
        uncached_sec,
        warmup_sec,
        cached_repeat_sec,
    )
    return {
        "rows": float(uncached_rows),
        "uncached_sec": round(uncached_sec, 4),
        "warmup_sec": round(warmup_sec, 4),
        "cached_repeat_sec": round(cached_repeat_sec, 4),
    }


def configure_korean_font() -> Optional[str]:
    """Configure an available Korean font for matplotlib and disable minus-sign garbling."""
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen: Optional[str] = None
    for candidate in PREFERRED_KOREAN_FONTS:
        if candidate in installed:
            chosen = candidate
            break

    if chosen:
        plt.rcParams["font.family"] = chosen
        logger.info("Configured matplotlib Korean font: %s", chosen)
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
        logger.warning("No Korean system font found; falling back to DejaVu Sans.")

    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", rc={"font.family": plt.rcParams["font.family"], "axes.unicode_minus": False})
    return chosen


def plot_region_risk_distribution(pred_df: pd.DataFrame, charts_dir: Path) -> Path:
    """Plot predicted respiratory risk level distribution across regions with fixed semantic colors."""
    configure_korean_font()
    charts_dir.mkdir(parents=True, exist_ok=True)
    out_path = charts_dir / "region_risk_distribution.png"

    df = pred_df.copy()
    if "predicted_risk_level" in df.columns:
        df["predicted_level"] = df["predicted_risk_level"].round().clip(0, 3).astype(int)
    elif "predicted_level" not in df.columns:
        if "prediction" in df.columns:
            df["predicted_level"] = df["prediction"].round().clip(0, 3).astype(int)
        else:
            df["predicted_level"] = df["risk_level"].astype(int)

    df["risk_label"] = df["predicted_level"].map(
        lambda x: f"{int(x)}: {RISK_LEVEL_LABELS.get(int(x), '기타')}"
    )
    ct = pd.crosstab(df["region_code"], df["risk_label"], normalize="index") * 100.0
    ordered_cols = sorted(ct.columns)
    ct = ct[ordered_cols]

    semantic_palette = {
        "0: 낮음": "#2ca02c",
        "1: 보통": "#f7dc6f",
        "2: 높음": "#f39c12",
        "3: 매우높음": "#c0392b",
    }
    colors = [semantic_palette.get(col, "#7f8c8d") for col in ordered_cols]

    ax = ct.plot(kind="bar", stacked=True, figsize=(10, 6), color=colors, edgecolor="white")
    ax.set_title("지역별 미래 호흡기 위험 등급 예측 분포 (%)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("지역 코드 (Region Code)", fontsize=11)
    ax.set_ylabel("비율 (%)", fontsize=11)
    ax.set_ylim(0, 100)
    for container in ax.containers:
        labels = [f"{v:.1f}%" if v >= 6.0 else "" for v in container.datavalues]
        ax.bar_label(container, labels=labels, label_type="center", fontsize=8.5, color="#1f2933")
    plt.xticks(rotation=0)
    plt.legend(title="예측 위험 등급", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("Saved region risk distribution chart to %s", out_path)
    return out_path


def plot_feature_importance(
    importances: Sequence[Tuple[str, float]],
    charts_dir: Path,
    top_n: int = 15,
) -> Path:
    """Plot top-N feature importances as a horizontal bar chart."""
    configure_korean_font()
    charts_dir.mkdir(parents=True, exist_ok=True)
    out_path = charts_dir / "feature_importance.png"

    sorted_items = sorted(importances, key=lambda x: x[1], reverse=True)[:top_n]
    if not sorted_items:
        sorted_items = [("no_importance_available", 1.0)]

    imp_df = pd.DataFrame(sorted_items, columns=["feature", "importance"]).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, max(5, len(imp_df) * 0.38)))
    colors = sns.color_palette("viridis", len(imp_df))
    ax.barh(imp_df["feature"], imp_df["importance"], color=colors)
    ax.set_title(f"상위 {len(imp_df)}개 호흡기 위험 예측 Feature Importance", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("중요도 (Importance)", fontsize=11)
    ax.set_ylabel("피처 (Feature)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance chart to %s", out_path)
    return out_path


def plot_actual_vs_predicted_trend(
    trend_df: pd.DataFrame,
    charts_dir: Path,
    task: str = "classification",
) -> Path:
    """Plot time-series comparison of actual vs predicted risk target values."""
    configure_korean_font()
    charts_dir.mkdir(parents=True, exist_ok=True)
    out_path = charts_dir / "actual_vs_predicted_trend.png"

    df = trend_df.copy()
    df["timestamp_hour"] = pd.to_datetime(df["timestamp_hour"])
    actual_col = "target_risk_level" if task == "classification" else "target_risk_score"

    # Choose the region with the richest target variance in the test window
    region_std = df.groupby("region_code")[actual_col].std().fillna(0.0)
    top_region = str(region_std.idxmax()) if not region_std.empty else str(df["region_code"].iloc[0])
    full_region_df = df[df["region_code"] == top_region].sort_values("timestamp_hour")
    region_df = full_region_df.tail(120)

    y_label = "호흡기 위험 등급 (0~3)" if task == "classification" else "호흡기 위험 지수 (0~100)"

    if task == "classification":
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.step(
            region_df["timestamp_hour"],
            region_df[actual_col],
            where="post",
            label="실제값 (Actual)",
            color="#1f77b4",
            linewidth=2.0,
        )
        ax.step(
            region_df["timestamp_hour"],
            region_df["prediction"],
            where="post",
            label="예측값 (Predicted)",
            color="#d62728",
            linewidth=1.8,
            linestyle="--",
        )
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["0: 낮음", "1: 보통", "2: 높음", "3: 매우높음"])
        ax.set_ylim(-0.3, 3.3)
        ax.set_title(f"[{top_region}] 실제값 vs 예측값 시계열 추이 (테스트 구간)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("예측 기준 시각 t (KST, 3시간 후 t+3h 실제값 vs 예측값)", fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.legend(loc="upper right")
    else:
        pred_col = "predicted_risk_score" if "predicted_risk_score" in region_df.columns else "prediction"
        has_risk_base = "risk_score" in region_df.columns
        if has_risk_base:
            fig, (ax_top, ax_bot) = plt.subplots(
                2,
                1,
                figsize=(13, 7.6),
                sharex=True,
                gridspec_kw={"height_ratios": [2.2, 1.3]},
            )
        else:
            fig, ax_top = plt.subplots(figsize=(12, 5))

        ax_top.plot(
            region_df["timestamp_hour"],
            region_df[actual_col],
            label="실제값 (Actual t+3h)",
            color="#1f77b4",
            linewidth=2.0,
            marker="o",
            markersize=3,
        )
        ax_top.plot(
            region_df["timestamp_hour"],
            region_df[pred_col],
            label="예측값 (Predicted t+3h)",
            color="#d62728",
            linewidth=1.8,
            linestyle="--",
            marker="x",
            markersize=3.5,
        )
        if has_risk_base:
            ax_top.plot(
                region_df["timestamp_hour"],
                region_df["risk_score"],
                label="지속 예측 기준선 (현재 risk_score)",
                color="#7f8c8d",
                linewidth=1.2,
                linestyle=":",
                alpha=0.85,
            )
            ax_top.set_title(
                f"[{top_region}] 실제값 vs 예측값 추이 및 3시간 변화량 선행 예측 (테스트 구간)",
                fontsize=14,
                fontweight="bold",
                pad=12,
            )
            ax_top.set_ylabel(y_label, fontsize=11)
            ax_top.legend(loc="upper right")

            actual_delta = region_df[actual_col] - region_df["risk_score"]
            pred_delta = region_df[pred_col] - region_df["risk_score"]
            ax_bot.bar(
                region_df["timestamp_hour"],
                actual_delta,
                width=0.032,
                color="#3b82f6",
                alpha=0.35,
                label="실제 3h 변화량 (Actual Δ)",
            )
            ax_bot.axhline(0.0, color="#333333", linewidth=0.9)
            ax_bot.plot(
                region_df["timestamp_hour"],
                pred_delta,
                label="예측 3h 변화량 (Predicted Δ)",
                color="#d62728",
                linewidth=1.9,
                linestyle="--",
                marker="x",
                markersize=3.2,
            )

            full_act_d = full_region_df[actual_col] - full_region_df["risk_score"]
            full_prd_d = full_region_df[pred_col] - full_region_df["risk_score"]
            delta_corr = float(full_act_d.corr(full_prd_d)) if len(full_region_df) > 1 else 0.0
            delta_corr = delta_corr if delta_corr == delta_corr else 0.0

            thr = 5.0
            big_mask = full_act_d.abs() >= thr
            if int(big_mask.sum()) < 5:
                thr = 2.0
                big_mask = full_act_d.abs() >= thr
            if int(big_mask.sum()) == 0:
                thr = 0.0
                big_mask = full_act_d.abs() >= thr

            hit_rate = float(((full_act_d[big_mask] > 0) == (full_prd_d[big_mask] > 0)).mean() * 100.0)
            badge = (
                f"[{top_region} 테스트 전체 n={len(full_region_df)}]\n"
                f"변화량 상관계수: {delta_corr:.3f} | |Δ|≥{thr:.0f} 방향 적중률: {hit_rate:.1f}%"
            )
            ax_bot.text(
                0.012,
                0.93,
                badge,
                transform=ax_bot.transAxes,
                va="top",
                ha="left",
                fontsize=9.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
            )
            ax_bot.set_ylabel("3시간 변화량 (Δ Risk)", fontsize=11)
            ax_bot.set_xlabel("예측 기준 시각 t (KST, 3시간 후 t+3h 실제값·변화량 vs 예측값)", fontsize=11)
            ax_bot.legend(loc="upper right")
        else:
            ax_top.set_title(f"[{top_region}] 실제값 vs 예측값 시계열 추이 (테스트 구간)", fontsize=14, fontweight="bold", pad=12)
            ax_top.set_xlabel("예측 기준 시각 t (KST, 3시간 후 t+3h 실제값 vs 예측값)", fontsize=11)
            ax_top.set_ylabel(y_label, fontsize=11)
            ax_top.legend(loc="upper right")

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved actual vs predicted trend chart to %s", out_path)
    return out_path


def plot_model_comparison(
    metrics_records: Sequence[Dict[str, Any]],
    charts_dir: Path,
    task: str = "classification",
) -> Path:
    """Plot side-by-side comparison of candidate models against PersistenceBaseline."""
    configure_korean_font()
    charts_dir.mkdir(parents=True, exist_ok=True)
    out_path = charts_dir / "model_comparison.png"

    df = pd.DataFrame(metrics_records)
    if task == "classification":
        preferred = ("accuracy", "f1", "macro_f1", "high_risk_recall")
        metric_cols = [c for c in preferred if c in df.columns]
        if len(metric_cols) < 3:
            metric_cols = [
                c
                for c in ("accuracy", "f1", "weighted_precision", "weighted_recall")
                if c in df.columns
            ]
        melted = df.melt(id_vars=["model_name"], value_vars=metric_cols, var_name="metric", value_name="score")

        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        sns.barplot(data=melted, x="metric", y="score", hue="model_name", ax=ax, palette="Set2")
        ax.set_title("분류 모델 vs 지속 예측 기준선 테스트 성능 비교", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("평가 지표 (Metric)", fontsize=11)
        ax.set_ylabel("Score (0 ~ 1)", fontsize=11)
        ax.set_ylim(0, 1.15)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
        ax.legend(title="모델 (Model)", bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        err_cols = [c for c in ("rmse", "mae") if c in df.columns]
        r2_cols = [c for c in ("r2", "delta_r2") if c in df.columns]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
        if err_cols:
            err_melted = df.melt(id_vars=["model_name"], value_vars=err_cols, var_name="metric", value_name="score")
            sns.barplot(data=err_melted, x="metric", y="score", hue="model_name", ax=ax1, palette="Set2")
            ax1.set_title("오차 지표 (낮을수록 우수)", fontsize=12, fontweight="bold")
            ax1.set_xlabel("오차 지표", fontsize=10)
            ax1.set_ylabel("Score Error", fontsize=10)
            max_err = float(err_melted["score"].max()) if not err_melted.empty else 12.0
            ax1.set_ylim(0, max_err * 1.2)
            for container in ax1.containers:
                ax1.bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)
            if ax1.get_legend() is not None:
                ax1.get_legend().remove()

        if r2_cols:
            r2_melted = df.melt(id_vars=["model_name"], value_vars=r2_cols, var_name="metric", value_name="score")
            sns.barplot(data=r2_melted, x="metric", y="score", hue="model_name", ax=ax2, palette="Set2")
            ax2.axhline(0.0, color="#555555", linewidth=1.0, linestyle="--")
            ax2.set_title("설명력 지표 (높을수록 우수, 0=기준선)", fontsize=12, fontweight="bold")
            ax2.set_xlabel("R2 지표", fontsize=10)
            ax2.set_ylabel("R2", fontsize=10)
            min_r2 = min(0.0, float(r2_melted["score"].min())) if not r2_melted.empty else 0.0
            max_r2 = max(0.2, float(r2_melted["score"].max())) if not r2_melted.empty else 1.0
            ax2.set_ylim(min_r2 - 0.08, max_r2 * 1.25)
            for container in ax2.containers:
                ax2.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
            ax2.legend(title="모델 (Model)", bbox_to_anchor=(1.02, 1), loc="upper left")

        fig.suptitle("회귀 모델 vs 지속 예측 기준선 테스트 성능 비교", fontsize=14, fontweight="bold", y=1.02)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison chart to %s", out_path)
    return out_path


def generate_all_report_charts(
    pred_df: pd.DataFrame,
    importances: Sequence[Tuple[str, float]],
    metrics_records: Sequence[Dict[str, Any]],
    charts_dir: Path = CHARTS_DIR,
    task: str = "classification",
) -> List[Path]:
    """Generate all visualization PNG reports in `charts_dir`."""
    saved: List[Path] = [
        plot_region_risk_distribution(pred_df, charts_dir),
        plot_feature_importance(importances, charts_dir),
        plot_actual_vs_predicted_trend(pred_df, charts_dir, task=task),
    ]
    if metrics_records:
        saved.append(plot_model_comparison(metrics_records, charts_dir, task=task))
    return saved


def _main() -> int:
    parser = argparse.ArgumentParser(description="Generate visualization charts from saved predictions and metadata.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_MODEL_PATH.parent / f"{DEFAULT_MODEL_PATH.name}_metadata.json",
    )
    parser.add_argument("--charts-dir", type=Path, default=CHARTS_DIR)
    parser.add_argument(
        "--split",
        type=str,
        choices=["test", "all"],
        default="test",
        help="Filter predictions to held-out 'test' split using metadata test_start_timestamp (default: test).",
    )
    args = parser.parse_args()

    if not args.predictions.exists():
        raise FileNotFoundError(f"Predictions file not found: {args.predictions}")

    pred_df = pd.read_parquet(args.predictions)
    importances: List[Tuple[str, float]] = []
    metrics_records: List[Dict[str, Any]] = []
    task = "classification"
    if args.metadata.exists():
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
        task = meta.get("task", "classification")
        importances = [tuple(item) for item in meta.get("feature_importances", [])]
        metrics_records = meta.get("model_results", [])
        test_start_ts = meta.get("test_start_timestamp")
        if args.split == "test" and test_start_ts and "timestamp_hour" in pred_df.columns:
            ts_series = pd.to_datetime(pred_df["timestamp_hour"])
            filtered = pred_df[ts_series >= pd.to_datetime(test_start_ts)]
            if not filtered.empty:
                pred_df = filtered.copy()
                logger.info(
                    "Filtered standalone report predictions to test split >= %s (%d rows).",
                    test_start_ts,
                    len(pred_df),
                )

    generate_all_report_charts(
        pred_df=pred_df,
        importances=importances,
        metrics_records=metrics_records,
        charts_dir=args.charts_dir,
        task=task,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
