# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal MLOps-style batch pipeline that loads OHLCV market data, computes a
rolling mean on the `close` column, generates a binary trading signal, and
writes structured metrics + detailed logs.

---

## Project structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Reproducibility config (seed, window, version)
├── data.csv         # 10 000-row OHLCV dataset
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful local run
├── run.log          # Sample log from a successful local run
└── README.md
```

---

## Local run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to **stdout** and written to `metrics.json`.
Detailed logs are written to `run.log`.

---

## Docker build & run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- bundles `data.csv` and `config.yaml` at build time
- runs the pipeline on startup
- prints `metrics.json` content to stdout
- exits with code **0** on success, **non-zero** on failure

---

## Config reference (`config.yaml`)

| Key       | Type   | Description                                      |
|-----------|--------|--------------------------------------------------|
| `seed`    | int    | NumPy random seed for deterministic runs         |
| `window`  | int    | Rolling window size (number of periods)          |
| `version` | string | Pipeline version tag included in output metrics  |

---

## Signal logic

1. `rolling_mean` = rolling mean of `close` over `window` periods  
   (first `window - 1` rows are `NaN` and excluded from signal computation)
2. `signal = 1` if `close > rolling_mean`, else `0`
3. `signal_rate = mean(signal)` over all valid (non-NaN) rows

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 24,
  "seed": 42,
  "status": "success"
}
```

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

> Metrics are written in **both** success and error cases.

---

## Reproducibility

Setting `seed` in `config.yaml` and passing it to `numpy.random.seed()` ensures
deterministic output across runs on the same data. The rolling mean computation
is fully deterministic given the same `window` and input data.
