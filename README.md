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

## Pipeline Diagram

```mermaid
flowchart LR
    A[Open-Meteo Historical API] --> B[input_data historical rows]
    C[Open-Meteo Forecast API] --> D[input_data forecast rows]
    B --> E[train_model]
    E --> F[rain_predictor.joblib]
    D --> G[batch_predict]
    F --> G
    G --> H[predictions]
    I[scheduler] --> C
    I --> G
```

## Stack

- Python 3.12
- PostgreSQL 17 via Docker Compose
- scikit-learn
- SQLAlchemy + psycopg
- APScheduler

## Project Structure

```text
practice7/
├── src/
│   └── weather_batch/
│       ├── clients/
│       │   └── open_meteo.py
│       ├── core/
│       │   ├── config.py
│       │   ├── db.py
│       │   └── init_db.py
│       ├── jobs/
│       │   └── scheduler.py
│       ├── ml/
│       │   └── features.py
│       └── pipelines/
│           ├── batch_predict.py
│           ├── ingest_data.py
│           └── train_model.py
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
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
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 365
```

2. Train the model:

```bash
python -m src.weather_batch.pipelines.train_model --n-estimators 200 --tune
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
- total rows: `8760`
- date range: `2025-05-02 00:00:00` to `2026-05-01 23:00:00`
- train split: `7008`
- test split: `1752`
- split strategy: `time_based`

Historical target distribution:
- `rain`: `1023` rows (`11.68%`)
- `no_rain`: `7737` rows (`88.32%`)

This is a clearly imbalanced classification problem, so accuracy alone is not enough.

![Historical class distribution](assets/class_distribution.svg)

## Latest Run Results

Commands executed on a clean database:

```bash
python -m src.weather_batch.core.init_db
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 365
python -m src.weather_batch.pipelines.train_model --n-estimators 200 --tune
python -m src.weather_batch.pipelines.ingest_data --mode forecast --forecast-days 3
python -m src.weather_batch.pipelines.batch_predict
```

Observed results:
- historical ingestion processed `8760` rows
- training saved `artifacts/rain_predictor.joblib`
- hyperparameter tuning selected:
  - `n_estimators = 200`
  - `max_depth = 20`
  - `min_samples_leaf = 6`
  - `class_weight = balanced`
- forecast ingestion inserted `72` rows
- batch prediction stored `72` predictions

Database state after the run:
- `historical` rows in `input_data`: `8760`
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
| Accuracy | 0.8562 |
| Precision | 0.3938 |
| Recall | 0.4363 |
| F1 | 0.4140 |
| Weighted F1 | 0.8593 |
| Macro F1 | 0.6660 |

Per-class test performance:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `no_rain` | 0.9246 | 0.9115 | 0.9180 | 1548 |
| `rain` | 0.3938 | 0.4363 | 0.4140 | 204 |

Interpretation:
- the larger historical window plus tuning improved the minority-class behavior substantially
- accuracy dropped slightly compared with the most conservative model, but `rain` recall and `rain` F1 improved a lot
- the dataset is still strongly imbalanced, so the model remains much stronger on `no_rain` than on `rain`

![Latest model metrics](assets/model_metrics.svg)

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
