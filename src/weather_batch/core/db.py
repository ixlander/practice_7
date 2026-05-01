from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.weather_batch.core.config import DATABASE_URL, MODEL_PATH

CREATE_INPUT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS input_data (
    id SERIAL PRIMARY KEY,
    observation_time TIMESTAMP NOT NULL,
    data_source VARCHAR(16) NOT NULL,
    location_name VARCHAR(64) NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    temperature_2m DOUBLE PRECISION NOT NULL,
    relative_humidity_2m DOUBLE PRECISION NOT NULL,
    surface_pressure DOUBLE PRECISION NOT NULL,
    wind_speed_10m DOUBLE PRECISION NOT NULL,
    cloud_cover DOUBLE PRECISION NOT NULL,
    precipitation DOUBLE PRECISION,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (data_source IN ('historical', 'forecast')),
    UNIQUE (observation_time, latitude, longitude, data_source)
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
    "CREATE INDEX IF NOT EXISTS idx_input_data_source ON input_data (data_source);",
    "CREATE INDEX IF NOT EXISTS idx_input_data_location_name ON input_data (location_name);",
    "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions (prediction_timestamp);",
]

ALTER_INPUT_DATA_SQL = [
    "ALTER TABLE input_data ADD COLUMN IF NOT EXISTS data_source VARCHAR(16);",
    "ALTER TABLE input_data ADD COLUMN IF NOT EXISTS location_name VARCHAR(64);",
    "UPDATE input_data SET data_source = COALESCE(data_source, 'historical') WHERE data_source IS NULL;",
    "UPDATE input_data SET location_name = COALESCE(location_name, 'primary_location') WHERE location_name IS NULL;",
    "ALTER TABLE input_data ALTER COLUMN data_source SET NOT NULL;",
    "ALTER TABLE input_data ALTER COLUMN location_name SET NOT NULL;",
    "ALTER TABLE input_data DROP CONSTRAINT IF EXISTS input_data_observation_time_latitude_longitude_key;",
    (
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'input_data_observation_time_latitude_longitude_data_source_key') THEN "
        "ALTER TABLE input_data ADD CONSTRAINT input_data_observation_time_latitude_longitude_data_source_key "
        "UNIQUE (observation_time, latitude, longitude, data_source); "
        "END IF; "
        "END $$;"
    ),
    "ALTER TABLE input_data DROP CONSTRAINT IF EXISTS input_data_data_source_check;",
    (
        "ALTER TABLE input_data "
        "ADD CONSTRAINT input_data_data_source_check "
        "CHECK (data_source IN ('historical', 'forecast'));"
    ),
]


def get_engine() -> Engine:
    return create_engine(DATABASE_URL, future=True)


def ensure_artifact_dir() -> None:
    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)


def init_db(engine: Engine | None = None) -> None:
    active_engine = engine or get_engine()
    with active_engine.begin() as connection:
        connection.execute(text(CREATE_INPUT_TABLE_SQL))
        for statement in ALTER_INPUT_DATA_SQL:
            connection.execute(text(statement))
        connection.execute(text(CREATE_PREDICTIONS_TABLE_SQL))
        for statement in CREATE_INDEXES_SQL:
            connection.execute(text(statement))
