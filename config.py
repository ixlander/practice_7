from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/weather_ml",
)
LATITUDE = float(os.getenv("LATITUDE", "51.2278"))
LONGITUDE = float(os.getenv("LONGITUDE", "51.3865"))
TIMEZONE = os.getenv("TIMEZONE", "Asia/Qyzylorda")
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/rain_predictor.joblib")
SCHEDULER_INTERVAL_MINUTES = int(os.getenv("SCHEDULER_INTERVAL_MINUTES", "5"))
