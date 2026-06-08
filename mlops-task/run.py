"""
MLOps Batch Job — Rolling Mean Signal Pipeline
Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
import io
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log output")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%dT%H:%M:%S")

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Metrics writer
# ---------------------------------------------------------------------------

def write_metrics(path: str, payload: dict) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(p) as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping/dict at the top level")

    required = {"seed", "window", "version"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"Config is missing required keys: {missing}")

    if not isinstance(cfg["seed"], int):
        raise TypeError(f"Config 'seed' must be an integer, got {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(f"Config 'version' must be a non-empty string")

    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str) -> pd.DataFrame:
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if p.stat().st_size == 0:
        raise ValueError("Input file is empty")

    # The provided CSV has each row wrapped in double-quotes (e.g. "a,b,c").
    # pandas quoting=csv.QUOTE_ALL treats each row as a single quoted field.
    # We normalise by stripping the outer quotes before parsing.
    try:
        raw_lines = p.read_text(encoding="utf-8").splitlines()
        cleaned = "\n".join(line.strip().strip('"') for line in raw_lines if line.strip())
        df = pd.read_csv(io.StringIO(cleaned))
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("CSV file contains no data rows")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {df.columns.tolist()}"
        )

    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise ValueError("Column 'close' must contain numeric values")

    return df


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_rolling_mean(close: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling mean with min_periods=window so the first (window-1)
    rows are NaN. These rows are excluded from signal computation.
    """
    return close.rolling(window=window, min_periods=window).mean()


def compute_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal = NaN).
    """
    signal = pd.Series(np.nan, index=close.index)
    valid = rolling_mean.notna()
    signal[valid] = (close[valid] > rolling_mean[valid]).astype(int)
    return signal


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    t_start = time.time()

    logger = setup_logging(args.log_file)
    logger.info("=== Job start ===")
    logger.info(f"Input:   {args.input}")
    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {args.output}")
    logger.info(f"Log:     {args.log_file}")

    version = "unknown"  # fallback before config is loaded

    try:
        # ------------------------------------------------------------------
        # 1. Load + validate config
        # ------------------------------------------------------------------
        logger.info("Loading config …")
        cfg = load_config(args.config)
        seed    = cfg["seed"]
        window  = cfg["window"]
        version = cfg["version"]
        logger.info(f"Config loaded — seed={seed}, window={window}, version={version}")

        # Set seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set to {seed}")

        # ------------------------------------------------------------------
        # 2. Load + validate dataset
        # ------------------------------------------------------------------
        logger.info(f"Loading dataset from '{args.input}' …")
        df = load_dataset(args.input)
        rows_total = len(df)
        logger.info(f"Dataset loaded — {rows_total} rows, columns: {df.columns.tolist()}")

        # ------------------------------------------------------------------
        # 3. Rolling mean
        # ------------------------------------------------------------------
        logger.info(f"Computing rolling mean (window={window}) …")
        df["rolling_mean"] = compute_rolling_mean(df["close"], window)
        nan_count = df["rolling_mean"].isna().sum()
        logger.info(
            f"Rolling mean computed — {nan_count} leading NaN rows "
            f"(first {window - 1} rows excluded from signal)"
        )

        # ------------------------------------------------------------------
        # 4. Signal generation
        # ------------------------------------------------------------------
        logger.info("Generating binary signal (close > rolling_mean → 1, else 0) …")
        df["signal"] = compute_signal(df["close"], df["rolling_mean"])
        valid_signals = df["signal"].dropna()
        rows_processed = len(valid_signals)
        signal_rate = float(valid_signals.mean())
        logger.info(
            f"Signal generated — rows_with_signal={rows_processed}, "
            f"signal_rate={signal_rate:.6f}"
        )

        # ------------------------------------------------------------------
        # 5. Metrics + timing
        # ------------------------------------------------------------------
        latency_ms = int((time.time() - t_start) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_total,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics)
        logger.info(f"Metrics written to '{args.output}'")
        logger.info(f"Metrics summary: {json.dumps(metrics)}")
        logger.info(f"=== Job end — status=success, latency={latency_ms}ms ===")

        # Print final metrics to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = int((time.time() - t_start) * 1000)
        logger.error(f"Pipeline failed: {exc}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        }

        try:
            write_metrics(args.output, error_metrics)
            logger.error(f"Error metrics written to '{args.output}'")
        except Exception as write_exc:
            logger.error(f"Could not write error metrics: {write_exc}")

        logger.info(f"=== Job end — status=error, latency={latency_ms}ms ===")
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
