from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.weather_batch.core.config import DATABASE_URL, MODEL_PATH

CREATE_INPUT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS input_data (
    id SERIAL PRIMARY KEY,
    observation_time TIMESTAMP NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    temperature_2m DOUBLE PRECISION NOT NULL,
    relative_humidity_2m DOUBLE PRECISION NOT NULL,
    surface_pressure DOUBLE PRECISION NOT NULL,
    wind_speed_10m DOUBLE PRECISION NOT NULL,
    cloud_cover DOUBLE PRECISION NOT NULL,
    precipitation DOUBLE PRECISION,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (observation_time, latitude, longitude)
);
"""

CREATE_PREDICTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    input_data_id INTEGER NOT NULL UNIQUE REFERENCES input_data(id) ON DELETE CASCADE,
    prediction BOOLEAN NOT NULL,
    prediction_label VARCHAR(16) NOT NULL,
    prediction_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_input_data_observation_time ON input_data (observation_time);",
    "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions (prediction_timestamp);",
]


def get_engine() -> Engine:
    return create_engine(DATABASE_URL, future=True)


def ensure_artifact_dir() -> None:
    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)


def init_db(engine: Engine | None = None) -> None:
    active_engine = engine or get_engine()
    with active_engine.begin() as connection:
        connection.execute(text(CREATE_INPUT_TABLE_SQL))
        connection.execute(text(CREATE_PREDICTIONS_TABLE_SQL))
        for statement in CREATE_INDEXES_SQL:
            connection.execute(text(statement))
