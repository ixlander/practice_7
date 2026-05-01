from __future__ import annotations

import pandas as pd

BASE_FEATURES = [
    "latitude",
    "longitude",
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "cloud_cover",
]
FEATURE_COLUMNS = BASE_FEATURES + ["hour", "month"]


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["observation_time"] = pd.to_datetime(prepared["observation_time"])
    prepared["hour"] = prepared["observation_time"].dt.hour
    prepared["month"] = prepared["observation_time"].dt.month
    return prepared


def build_training_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    prepared = prepare_features(frame)
    target = (prepared["precipitation"] > 0).astype(int)
    return prepared[FEATURE_COLUMNS], target


def build_inference_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_features(frame)
    return prepared[FEATURE_COLUMNS]
