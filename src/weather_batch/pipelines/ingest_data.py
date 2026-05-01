from __future__ import annotations

import argparse
from datetime import date, timedelta

from sqlalchemy import text

from src.weather_batch.clients.open_meteo import (
    fetch_forecast_weather,
    fetch_historical_weather,
)
from src.weather_batch.core.config import LATITUDE, LONGITUDE, TIMEZONE
from src.weather_batch.core.db import get_engine, init_db

UPSERT_INPUT_SQL = """
INSERT INTO input_data (
    observation_time,
    data_source,
    latitude,
    longitude,
    temperature_2m,
    relative_humidity_2m,
    surface_pressure,
    wind_speed_10m,
    cloud_cover,
    precipitation
)
VALUES (
    :observation_time,
    :data_source,
    :latitude,
    :longitude,
    :temperature_2m,
    :relative_humidity_2m,
    :surface_pressure,
    :wind_speed_10m,
    :cloud_cover,
    :precipitation
)
ON CONFLICT (observation_time, latitude, longitude, data_source)
DO UPDATE SET
    temperature_2m = EXCLUDED.temperature_2m,
    relative_humidity_2m = EXCLUDED.relative_humidity_2m,
    surface_pressure = EXCLUDED.surface_pressure,
    wind_speed_10m = EXCLUDED.wind_speed_10m,
    cloud_cover = EXCLUDED.cloud_cover,
    precipitation = EXCLUDED.precipitation;
"""


def ingest_records(records: list[dict], data_source: str) -> int:
    engine = get_engine()
    init_db(engine)
    records_with_source = [{**record, "data_source": data_source} for record in records]
    with engine.begin() as connection:
        connection.execute(text(UPSERT_INPUT_SQL), records_with_source)
    return len(records_with_source)


def run_historical_ingestion(
    start_date: date,
    end_date: date,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    timezone: str = TIMEZONE,
) -> int:
    records = fetch_historical_weather(
        start_date=start_date,
        end_date=end_date,
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
    )
    inserted = ingest_records(records, data_source="historical")
    print(
        f"Ingested {inserted} historical hourly records "
        f"for {latitude}, {longitude} from {start_date} to {end_date}."
    )
    return inserted


def run_forecast_ingestion(
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    timezone: str = TIMEZONE,
    forecast_days: int = 2,
) -> int:
    records = fetch_forecast_weather(
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
        forecast_days=forecast_days,
    )
    inserted = ingest_records(records, data_source="forecast")
    print(f"Ingested {inserted} forecast hourly records for {latitude}, {longitude}.")
    return inserted


def _default_history_range(days: int) -> tuple[date, date]:
    end_date = date.today() - timedelta(days=1)
    start_date = end_date - timedelta(days=days - 1)
    return start_date, end_date


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Open-Meteo weather data into PostgreSQL.")
    parser.add_argument("--mode", choices=["historical", "forecast"], default="forecast")
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--history-days", type=int, default=90)
    parser.add_argument("--forecast-days", type=int, default=2)
    parser.add_argument("--latitude", type=float, default=LATITUDE)
    parser.add_argument("--longitude", type=float, default=LONGITUDE)
    parser.add_argument("--timezone", default=TIMEZONE)
    args = parser.parse_args()

    if args.mode == "historical":
        start_date, end_date = args.start_date, args.end_date
        if start_date is None or end_date is None:
            start_date, end_date = _default_history_range(args.history_days)
        run_historical_ingestion(
            start_date=start_date,
            end_date=end_date,
            latitude=args.latitude,
            longitude=args.longitude,
            timezone=args.timezone,
        )
        return

    run_forecast_ingestion(
        latitude=args.latitude,
        longitude=args.longitude,
        timezone=args.timezone,
        forecast_days=args.forecast_days,
    )


if __name__ == "__main__":
    main()
