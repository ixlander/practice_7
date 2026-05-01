from __future__ import annotations

from datetime import date

import requests

from src.weather_batch.core.config import LATITUDE, LONGITUDE, TIMEZONE

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_FIELDS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "cloud_cover",
    "precipitation",
]


def fetch_historical_weather(
    start_date: date,
    end_date: date,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    timezone: str = TIMEZONE,
) -> list[dict]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(HOURLY_FIELDS),
        "timezone": timezone,
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=60)
    response.raise_for_status()
    return _hourly_payload_to_records(response.json(), latitude, longitude)


def fetch_forecast_weather(
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    timezone: str = TIMEZONE,
    forecast_days: int = 2,
) -> list[dict]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_FIELDS),
        "timezone": timezone,
        "forecast_days": forecast_days,
    }
    response = requests.get(FORECAST_URL, params=params, timeout=60)
    response.raise_for_status()
    return _hourly_payload_to_records(response.json(), latitude, longitude)


def _hourly_payload_to_records(payload: dict, latitude: float, longitude: float) -> list[dict]:
    hourly = payload["hourly"]
    times = hourly["time"]
    records: list[dict] = []

    for index, observation_time in enumerate(times):
        record = {
            "observation_time": observation_time,
            "latitude": latitude,
            "longitude": longitude,
        }
        for field in HOURLY_FIELDS:
            value = hourly[field][index]
            record[field] = 0.0 if value is None else float(value)
        records.append(record)

    return records
