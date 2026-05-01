# Practical Task 7: Batch Prediction Pipeline

This project implements a scheduled batch ML pipeline with:
- `Open-Meteo` as the external data source
- `PostgreSQL` as the system of record
- `RandomForestClassifier` for `rain` vs `no_rain` prediction
- `APScheduler` for periodic execution

The pipeline is intentionally split into two data flows:
- `historical` rows are used only for model training
- `forecast` rows are used only for batch inference

This separation prevents retraining on forecast data and removes the main data leakage issue from the earlier version.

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
├── assets/
│   ├── class_distribution.svg
│   └── model_metrics.svg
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
- `location_name`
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
- `latitude`
- `longitude`
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `wind_speed_10m`
- `cloud_cover`
- `hour`
- `month`

The model does not use `precipitation` as an input feature, because it defines the label.

## Leakage Fix

The current version addresses two modeling issues:

1. Training data contamination:
- `train_model.py` trains only on `data_source = 'historical'`
- forecast rows are never used for retraining

2. Temporal evaluation leakage:
- the train/test split is time-based instead of random
- the model trains on earlier observations and is evaluated on later observations

## Multi-City Setup

The current configuration uses four Kazakhstan cities with different regional weather patterns:
- `Astana`
- `Almaty`
- `Kyzylorda`
- `Aktau`

This makes the dataset larger and more diverse than a single-city setup while still keeping the problem coherent.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local environment file:

```bash
copy .env.example .env
```

Current `.env` layout:

```env
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/weather_ml
LOCATIONS=Astana:51.1694:71.4491;Almaty:43.2389:76.8897;Kyzylorda:44.8488:65.4823;Aktau:43.6532:51.1975
TIMEZONE=Asia/Qyzylorda
MODEL_PATH=artifacts/rain_predictor.joblib
SCHEDULER_INTERVAL_MINUTES=5
```

Start PostgreSQL:

```bash
docker compose up -d
```

Initialize the schema:

```bash
python -m src.weather_batch.core.init_db
```

## Run The Pipeline Manually

1. Load historical training data for all configured cities:

```bash
python -m src.weather_batch.pipelines.ingest_data --mode historical --history-days 365
```

2. Train the model with time-series tuning:

```bash
python -m src.weather_batch.pipelines.train_model --n-estimators 200 --tune
```

3. Load forecast batch data for all configured cities:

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
- the local `.env` uses `5` minutes

## Data Source

Open-Meteo documentation used for the API shape:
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
- total rows: `35040`
- locations: `4`
- city list: `Aktau`, `Almaty`, `Astana`, `Kyzylorda`
- date range: `2025-05-02 00:00:00` to `2026-05-01 23:00:00`
- train split: `28032`
- test split: `7008`
- split strategy: `time_based`

Historical target distribution:
- `rain`: `2741` rows (`7.82%`)
- `no_rain`: `32299` rows (`92.18%`)

This is a strongly imbalanced classification problem, so accuracy alone is not enough.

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
- historical ingestion inserted `8760` rows for each of 4 cities
- total historical rows: `35040`
- forecast ingestion inserted `72` rows for each of 4 cities
- total forecast rows: `288`
- tuning selected:
  - `n_estimators = 400`
  - `max_depth = 12`
  - `min_samples_leaf = 6`
  - `class_weight = balanced`

Database state after the run:
- `historical` rows in `input_data`: `35040`
- `forecast` rows in `input_data`: `288`
- total rows in `predictions`: `288`
- pending forecast rows after scoring: `0`

Forecast prediction distribution:
- `no_rain`: `253`
- `rain`: `35`

Predictions by city:
- `Aktau`: `72`
- `Almaty`: `72`
- `Astana`: `72`
- `Kyzylorda`: `72`

## Model Metrics

Metrics from the latest time-based evaluation:

| Metric | Value |
|---|---:|
| Accuracy | 0.8432 |
| Precision | 0.3601 |
| Recall | 0.6694 |
| F1 | 0.4683 |
| Weighted F1 | 0.8627 |
| Macro F1 | 0.6882 |

Per-class test performance:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `no_rain` | 0.9578 | 0.8632 | 0.9080 | 6285 |
| `rain` | 0.3601 | 0.6694 | 0.4683 | 723 |

Interpretation:
- the larger multi-city dataset improved `rain` recall substantially
- the tuned model now catches many more rainy hours than the earlier single-city version
- precision on `rain` is still modest because the problem remains highly imbalanced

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
