# Practical Task 7: Batch Prediction Pipeline

This project implements a scheduled batch ML pipeline with:
- `Open-Meteo` as the external data source
- `PostgreSQL` as the system of record
- `RandomForestClassifier` for `rain` vs `no_rain` prediction
- `APScheduler` for periodic execution

The pipeline is intentionally split into two data flows:
- `historical` rows are used only for model training
- `forecast` rows are used only for batch inference

This separation avoids mixing forecast data into retraining and removes the main data leakage issue from the earlier version.

## Stack

- Python 3.12
- PostgreSQL 17 via Docker Compose
- scikit-learn
- SQLAlchemy + psycopg
- APScheduler

## Project Structure

```text
practice7/
|-- docker-compose.yml
|-- requirements.txt
|-- .env.example
|-- README.md
`-- src/
    `-- weather_batch/
        |-- clients/
        |   `-- open_meteo.py
        |-- core/
        |   |-- config.py
        |   |-- db.py
        |   `-- init_db.py
        |-- jobs/
        |   `-- scheduler.py
        |-- ml/
        |   `-- features.py
        `-- pipelines/
            |-- batch_predict.py
            |-- ingest_data.py
            `-- train_model.py
```

## Database Schema

### `input_data`

- `id`
- `observation_time`
- `data_source`
- `latitude`
- `longitude`
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `wind_speed_10m`
- `cloud_cover`
- `precipitation`
- `created_at`

`data_source` is one of:
- `historical`
- `forecast`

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

Target definition:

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

The model does not use `precipitation` as an input feature, because it defines the label.

## Leakage Fix

The current version addresses two important modeling issues:

1. Training data contamination:
- `train_model.py` now trains only on rows where `data_source = 'historical'`
- forecast rows are never used for retraining

2. Temporal evaluation leakage:
- the train/test split is now time-based instead of random
- the model trains on earlier observations and is evaluated on later observations

This produces a more realistic estimate than a shuffled split, especially for time-indexed weather data.

## Setup

Install dependencies:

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

1. Load historical training data:

```bash
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 120
```

2. Train the model:

```bash
python -m src.weather_batch.pipelines.train_model --n-estimators 200
```

3. Load forecast batch data:

```bash
python -m src.weather_batch.pipelines.ingest_data --mode forecast --forecast-days 3
```

4. Run batch prediction:

```bash
python -m src.weather_batch.pipelines.batch_predict
```

Behavior:
- `historical` ingestion inserts training-ready rows into `input_data`
- `forecast` ingestion inserts inference-ready rows into `input_data`
- `batch_predict` scores only forecast rows that do not yet exist in `predictions`

## Run The Scheduler

Start periodic execution:

```bash
python -m src.weather_batch.jobs.scheduler
```

Behavior:
- runs one ingestion + prediction cycle immediately on startup
- then repeats every `SCHEDULER_INTERVAL_MINUTES`
- by default, the local `.env` uses `5` minutes

## Data Source

Open-Meteo documentation used for the current API shape:
- Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
- Forecast API docs: https://open-meteo.com/en/docs

Hourly fields used in the pipeline:
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `wind_speed_10m`
- `cloud_cover`
- `precipitation`

## Dataset Summary

The current training dataset is built only from historical rows stored in PostgreSQL.

Historical training dataset:
- total rows: `2880`
- date range: `2026-01-02 00:00:00` to `2026-05-01 23:00:00`
- train split: `2304`
- test split: `576`
- split strategy: `time_based`

Historical target distribution:
- `rain`: `356` rows (`12.36%`)
- `no_rain`: `2524` rows (`87.64%`)

This is a clearly imbalanced classification problem, so accuracy alone is not enough.

## Latest Run Results

Commands executed on a clean database:

```bash
python -m src.weather_batch.core.init_db
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 120
python -m src.weather_batch.pipelines.train_model --n-estimators 200
python -m src.weather_batch.pipelines.ingest_data --mode forecast --forecast-days 3
python -m src.weather_batch.pipelines.batch_predict
```

Observed results:
- historical ingestion inserted `2880` rows
- training saved `artifacts/rain_predictor.joblib`
- forecast ingestion inserted `72` rows
- batch prediction stored `72` predictions

Database state after the run:
- `historical` rows in `input_data`: `2880`
- `forecast` rows in `input_data`: `72`
- total rows in `predictions`: `72`

Forecast prediction distribution:
- `no_rain`: `61`
- `rain`: `11`

Example table state:
- forecast rows appear in `input_data` with `data_source = 'forecast'`
- those same rows receive one prediction each in `predictions`
- historical rows remain available for retraining, but are not scored by the batch predictor

## Model Metrics

Metrics from the latest time-based evaluation:

| Metric | Value |
|---|---:|
| Accuracy | 0.8646 |
| Precision | 0.4286 |
| Recall | 0.0390 |
| F1 | 0.0714 |
| Weighted F1 | 0.8126 |
| Macro F1 | 0.4992 |

Per-class test performance:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `no_rain` | 0.8699 | 0.9920 | 0.9270 | 499 |
| `rain` | 0.4286 | 0.0390 | 0.0714 | 77 |

Interpretation:
- the leakage fix made evaluation stricter and more realistic
- the model performs well on the majority `no_rain` class
- recall for `rain` is currently poor, which reflects the class imbalance and the harder time-based split

## Useful Commands

Check containers:

```bash
docker compose ps
```

Stop PostgreSQL:

```bash
docker compose down
```

Stop PostgreSQL and delete the volume:

```bash
docker compose down -v
```
