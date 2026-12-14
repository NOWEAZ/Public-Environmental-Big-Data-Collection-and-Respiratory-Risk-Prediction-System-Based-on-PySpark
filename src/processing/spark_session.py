"""SparkSession factory and local Windows/JDK runtime environment helper."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

from pyspark.sql import SparkSession

from config.settings import PROJECT_ROOT, SPARK_CONFIG

logger = logging.getLogger(__name__)


def _to_windows_short_path(path_str: str) -> str:
    """Convert a Windows path with spaces into an 8.3 short path when supported."""
    if os.name != "nt" or " " not in path_str:
        return path_str
    try:
        buf = ctypes.create_unicode_buffer(1024)
        res = ctypes.windll.kernel32.GetShortPathNameW(path_str, buf, len(buf))
        if res > 0 and buf.value:
            return buf.value
    except Exception:
        pass
    return path_str


def _prepend_path(directory: Path) -> None:
    dir_str = _to_windows_short_path(str(directory))
    current_path = os.environ.get("PATH", "")
    parts = current_path.split(os.pathsep) if current_path else []
    if dir_str not in parts:
        os.environ["PATH"] = dir_str + (os.pathsep + current_path if current_path else "")


def configure_runtime_env() -> None:
    """Configure Python worker paths and auto-discover local JDK / Hadoop tools."""
    py_exe = _to_windows_short_path(sys.executable)
    os.environ["PYSPARK_PYTHON"] = py_exe
    os.environ["PYSPARK_DRIVER_PYTHON"] = py_exe

    tools_dir = PROJECT_ROOT / ".tools"

    # Auto-discover portable JDK under .tools/ if JAVA_HOME is missing or invalid
    java_home = os.environ.get("JAVA_HOME", "").strip()
    java_bin_name = "java.exe" if os.name == "nt" else "java"
    if not java_home or not (Path(java_home) / "bin" / java_bin_name).exists():
        if tools_dir.exists():
            for candidate in sorted(tools_dir.glob("jdk*")):
                if (candidate / "bin" / java_bin_name).exists():
                    short_jdk = _to_windows_short_path(str(candidate))
                    os.environ["JAVA_HOME"] = short_jdk
                    _prepend_path(Path(short_jdk) / "bin")
                    logger.info("Configured JAVA_HOME from local tools: %s", short_jdk)
                    break

    # Auto-discover Hadoop winutils.exe on Windows if HADOOP_HOME is missing or invalid
    if os.name == "nt":
        hadoop_home = os.environ.get("HADOOP_HOME", "").strip()
        if not hadoop_home or not (Path(hadoop_home) / "bin" / "winutils.exe").exists():
            candidate_hadoop = tools_dir / "hadoop"
            if (candidate_hadoop / "bin" / "winutils.exe").exists():
                short_hadoop = _to_windows_short_path(str(candidate_hadoop))
                os.environ["HADOOP_HOME"] = short_hadoop
                _prepend_path(Path(short_hadoop) / "bin")
                logger.info("Configured HADOOP_HOME from local tools: %s", short_hadoop)


def create_spark_session(
    app_name: str = "RespiratoryRiskPipeline",
    master: Optional[str] = None,
    extra_configs: Optional[Dict[str, str]] = None,
) -> SparkSession:
    """Create and configure a SparkSession with Parquet/AQE optimizations."""
    configure_runtime_env()

    resolved_master = master or os.getenv("SPARK_MASTER", "local[*]")
    builder = SparkSession.builder.appName(app_name).master(resolved_master)

    merged_configs: Dict[str, str] = dict(SPARK_CONFIG)
    if extra_configs:
        merged_configs.update(extra_configs)

    if os.name == "nt" and os.environ.get("HADOOP_HOME"):
        hadoop_dir = os.environ["HADOOP_HOME"].replace("\\", "/")
        java_opts = merged_configs.get("spark.driver.extraJavaOptions", "")
        hadoop_prop = f"-Dhadoop.home.dir={hadoop_dir}"
        if hadoop_prop not in java_opts:
            merged_configs["spark.driver.extraJavaOptions"] = f"{java_opts} {hadoop_prop}".strip()

    for key, value in merged_configs.items():
        builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
