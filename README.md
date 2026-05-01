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

## Project Files

```text
practice7/
|- batch_predict.py
|- docker-compose.yml
|- ingest_data.py
|- init_db.py
|- scheduler.py
|- train_model.py
|- src/
|  |- weather_batch/
|  |  |- clients/
|  |  |  |- open_meteo.py
|  |  |- core/
|  |  |  |- config.py
|  |  |  |- db.py
|  |  |- jobs/
|  |  |  |- scheduler.py
|  |  |- ml/
|  |  |  |- features.py
|  |  |- pipelines/
|  |  |  |- batch_predict.py
|  |  |  |- ingest_data.py
|  |  |  |- train_model.py
|- requirements.txt
|- .env.example
|- README.md
```

Root-level `*.py` files are thin launchers so commands like `python train_model.py` still work.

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

Start PostgreSQL:

```bash
docker compose up -d
```

Initialize the schema:

```bash
python init_db.py
```

## Run The Pipeline Manually

### 1. Load historical data for training

This backfills 120 days of hourly weather into `input_data`:

```bash
python ingest_data.py --mode historical --history-days 120
```

### 2. Train the model

```bash
python train_model.py
```

This saves the model to `artifacts/rain_predictor.joblib`.

### 3. Load forecast data

```bash
python ingest_data.py --mode forecast --forecast-days 2
```

### 4. Run batch prediction

```bash
python batch_predict.py
```

This script:
- reads unscored rows from `input_data`
- loads the trained model
- predicts `rain` or `no_rain`
- inserts one row per input record into `predictions`

## Run The Scheduler

Start the automatic pipeline:

```bash
python scheduler.py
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

## Verification

Validated locally on May 2, 2026 with:
- PostgreSQL started through Docker Compose
- historical ingestion succeeded
- model training succeeded
- forecast ingestion succeeded
- batch prediction inserted predictions into PostgreSQL
- rerunning batch prediction inserted `0` new rows when everything was already scored

Observed local run:
- `input_data`: `2928` rows
- `predictions`: `2928` rows
- training accuracy: `0.9062`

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
