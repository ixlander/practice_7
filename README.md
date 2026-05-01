# Practical Task 7: Batch Prediction Pipeline

This project implements a scheduled batch ML pipeline with:
- `Open-Meteo` as the external data source
- `PostgreSQL` as the system of record
- `RandomForestClassifier` for `rain` vs `no_rain` prediction
- `APScheduler` for automatic periodic execution

The batch job reads rows from `input_data`, loads a trained model, generates predictions, and writes them to `predictions`.

## Stack

- Python 3.12
- PostgreSQL 17 via Docker Compose
- scikit-learn
- SQLAlchemy + psycopg
- APScheduler

## Project Structure

```text
practice7/
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── README.md
└── src/
    └── weather_batch/
        ├── clients/
        │   └── open_meteo.py
        ├── core/
        │   ├── config.py
        │   ├── db.py
        │   └── init_db.py
        ├── jobs/
        │   └── scheduler.py
        ├── ml/
        │   └── features.py
        └── pipelines/
            ├── batch_predict.py
            ├── ingest_data.py
            └── train_model.py
```

## Database Schema

### `input_data`

- `id`
- `observation_time`
- `latitude`
- `longitude`
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `wind_speed_10m`
- `cloud_cover`
- `precipitation`
- `created_at`

### `predictions`

- `id`
- `input_data_id`
- `prediction`
- `prediction_label`
- `prediction_timestamp`

`prediction` is stored as boolean:
- `true` -> `rain`
- `false` -> `no_rain`

## Model

The target is derived from weather observations:

```text
rain = 1 if precipitation > 0 else 0
```

Model features:
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `wind_speed_10m`
- `cloud_cover`
- `hour`
- `month`

The model intentionally does not use `precipitation` as an input feature, because it defines the label.

## Setup

Install dependencies in the existing virtual environment:

```bash
pip install -r requirements.txt
```

Create a local environment file:

```bash
copy .env.example .env
```

Default location in `.env.example`:
- latitude: `44.8488`
- longitude: `65.4823`
- timezone: `Asia/Qyzylorda`

Configuration used for the reported local results:
- latitude: `51.2278`
- longitude: `51.3865`
- timezone: `Asia/Qyzylorda`

Start PostgreSQL:

```bash
docker compose up -d
```

Initialize the schema:

```bash
python -m src.weather_batch.core.init_db
```

## Run The Pipeline Manually

### 1. Load historical data for training

This backfills 120 days of hourly weather into `input_data`:

```bash
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 120
```

### 2. Train the model

```bash
python -m src.weather_batch.pipelines.train_model
```

This saves the model to `artifacts/rain_predictor.joblib`.

### 3. Load forecast data

```bash
python -m src.weather_batch.pipelines.ingest_data --mode forecast --forecast-days 2
```

### 4. Run batch prediction

```bash
python -m src.weather_batch.pipelines.batch_predict
```

This script:
- reads unscored rows from `input_data`
- loads the trained model
- predicts `rain` or `no_rain`
- inserts one row per input record into `predictions`

## Run The Scheduler

Start the automatic pipeline:

```bash
python -m src.weather_batch.jobs.scheduler
```

Behavior:
- runs one ingestion + prediction cycle immediately on startup
- then repeats every `SCHEDULER_INTERVAL_MINUTES`
- uses forecast ingestion before each scoring run
- avoids duplicate predictions by scoring only rows not already present in `predictions`

Default schedule:

```text
every 5 minutes
```

## Useful Commands

Check running containers:

```bash
docker compose ps
```

Stop PostgreSQL:

```bash
docker compose down
```

Stop PostgreSQL and remove volume:

```bash
docker compose down -v
```

## Data Source

Open-Meteo documentation used for the current API shape:
- Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
- Forecast API docs: https://open-meteo.com/en/docs

The pipeline uses hourly weather fields from Open-Meteo:
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `wind_speed_10m`
- `cloud_cover`
- `precipitation`

## Dataset Summary

The model is trained from rows stored in PostgreSQL, not directly from the API. At training time, the dataset was built from `input_data` and covered:

- `5832` hourly rows
- date range: `2025-09-04 00:00:00` to `2026-05-04 23:00:00`
- training split: `4665` rows
- test split: `1167` rows

Derived target distribution:
- `rain`: `776` rows (`13.31%`)
- `no_rain`: `5056` rows (`86.69%`)

This is a clearly imbalanced binary classification problem, so accuracy alone is not enough. The README therefore reports precision, recall, and F1 in addition to accuracy.

## Latest Run Results

Commands executed locally against the current PostgreSQL database:

```bash
python -m src.weather_batch.core.init_db
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 120
python -m src.weather_batch.pipelines.train_model --n-estimators 200
python -m src.weather_batch.pipelines.ingest_data --mode forecast --forecast-days 3
python -m src.weather_batch.pipelines.batch_predict
```

Observed command results:
- schema initialization succeeded
- historical ingestion processed `2880` rows for `2026-01-02` to `2026-05-01`
- training succeeded and saved `artifacts/rain_predictor.joblib`
- forecast ingestion processed `72` rows
- batch prediction stored `24` new predictions

Database state after the run:
- `input_data`: `5832` rows
- `predictions`: `5832` rows
- prediction time range: `2026-05-01 20:32:58.235458` to `2026-05-01 20:58:18.064894`

Prediction label distribution in `predictions`:
- `no_rain`: `5126`
- `rain`: `706`

## Model Metrics

Metrics from the latest training run:

| Metric | Value |
|---|---:|
| Accuracy | 0.9203 |
| Precision | 0.8444 |
| Recall | 0.4903 |
| F1 | 0.6204 |
| Weighted F1 | 0.9110 |
| Macro F1 | 0.7879 |

Per-class test performance:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `no_rain` | 0.9266 | 0.9862 | 0.9555 | 1012 |
| `rain` | 0.8444 | 0.4903 | 0.6204 | 155 |

Interpretation:
- the model is strong on the majority `no_rain` class
- precision for `rain` is decent, but recall is much lower
- this is expected given the class imbalance and means the model misses part of the rainy hours
