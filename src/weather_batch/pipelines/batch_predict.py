from __future__ import annotations

import argparse
from datetime import UTC, datetime

import joblib
import pandas as pd
from sqlalchemy import text

from src.weather_batch.core.config import MODEL_PATH
from src.weather_batch.core.db import get_engine, init_db
from src.weather_batch.ml.features import build_inference_frame

SELECT_UNSCORED_ROWS_SQL = """
SELECT
    i.id,
    i.observation_time,
    i.latitude,
    i.longitude,
    i.temperature_2m,
    i.relative_humidity_2m,
    i.surface_pressure,
    i.wind_speed_10m,
    i.cloud_cover
FROM input_data AS i
LEFT JOIN predictions AS p
    ON p.input_data_id = i.id
WHERE i.data_source = 'forecast'
  AND p.input_data_id IS NULL
ORDER BY i.observation_time;
"""

INSERT_PREDICTIONS_SQL = """
INSERT INTO predictions (
    input_data_id,
    prediction,
    prediction_label,
    prediction_timestamp
)
VALUES (
    :input_data_id,
    :prediction,
    :prediction_label,
    :prediction_timestamp
)
ON CONFLICT (input_data_id) DO NOTHING;
"""


def run_batch_prediction(model_path: str = MODEL_PATH) -> int:
    engine = get_engine()
    init_db(engine)
    artifact = joblib.load(model_path)

    pending_rows = pd.read_sql_query(text(SELECT_UNSCORED_ROWS_SQL), engine)
    if pending_rows.empty:
        print("No new rows to score.")
        return 0

    features = build_inference_frame(pending_rows)
    predictions = artifact["pipeline"].predict(features)
    prediction_time = datetime.now(UTC)

    records = []
    for input_id, prediction in zip(pending_rows["id"], predictions, strict=True):
        prediction_int = int(prediction)
        records.append(
            {
                "input_data_id": int(input_id),
                "prediction": bool(prediction_int),
                "prediction_label": "rain" if prediction_int == 1 else "no_rain",
                "prediction_timestamp": prediction_time,
            }
        )

    with engine.begin() as connection:
        connection.execute(text(INSERT_PREDICTIONS_SQL), records)

    print(f"Stored {len(records)} predictions.")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score new weather rows with the trained model.")
    parser.add_argument("--model-path", default=MODEL_PATH)
    args = parser.parse_args()
    run_batch_prediction(model_path=args.model_path)


if __name__ == "__main__":
    main()
