from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class LocationConfig(TypedDict):
    name: str
    latitude: float
    longitude: float

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/weather_ml",
)
TIMEZONE = os.getenv("TIMEZONE", "Asia/Qyzylorda")
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/rain_predictor.joblib")
SCHEDULER_INTERVAL_MINUTES = int(os.getenv("SCHEDULER_INTERVAL_MINUTES", "5"))

DEFAULT_LOCATIONS = (
    "Astana:51.1694:71.4491;"
    "Almaty:43.2389:76.8897;"
    "Kyzylorda:44.8488:65.4823;"
    "Aktau:43.6532:51.1975"
)


def parse_locations(raw_value: str) -> list[LocationConfig]:
    locations: list[LocationConfig] = []
    for chunk in raw_value.split(";"):
        item = chunk.strip()
        if not item:
            continue
        name, latitude, longitude = item.split(":")
        locations.append(
            {
                "name": name,
                "latitude": float(latitude),
                "longitude": float(longitude),
            }
        )
    if not locations:
        raise ValueError("LOCATIONS must contain at least one location.")
    return locations


LOCATIONS = parse_locations(os.getenv("LOCATIONS", DEFAULT_LOCATIONS))
PRIMARY_LOCATION = LOCATIONS[0]
LOCATION_NAME = PRIMARY_LOCATION["name"]
LATITUDE = PRIMARY_LOCATION["latitude"]
LONGITUDE = PRIMARY_LOCATION["longitude"]
