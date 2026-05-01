from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/weather_ml",
)
LATITUDE = float(os.getenv("LATITUDE", "44.8488"))
LONGITUDE = float(os.getenv("LONGITUDE", "65.4823"))
TIMEZONE = os.getenv("TIMEZONE", "Asia/Qyzylorda")
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/rain_predictor.joblib")
SCHEDULER_INTERVAL_MINUTES = int(os.getenv("SCHEDULER_INTERVAL_MINUTES", "5"))
