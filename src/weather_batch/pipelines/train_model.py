from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from src.weather_batch.core.config import MODEL_PATH
from src.weather_batch.core.db import ensure_artifact_dir, get_engine, init_db
from src.weather_batch.ml.features import FEATURE_COLUMNS, build_training_frame

SELECT_TRAINING_DATA_SQL = """
SELECT
    observation_time,
    temperature_2m,
    relative_humidity_2m,
    surface_pressure,
    wind_speed_10m,
    cloud_cover,
    precipitation
FROM input_data
WHERE data_source = 'historical'
  AND precipitation IS NOT NULL
ORDER BY observation_time;
"""


def train_model(
    model_path: str = MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
) -> str:
    engine = get_engine()
    init_db(engine)
    training_data = pd.read_sql_query(text(SELECT_TRAINING_DATA_SQL), engine)

    if len(training_data) < 50:
        raise ValueError(
            "Not enough rows in input_data to train the model. "
            "Run historical ingestion first."
        )

    X, y = build_training_frame(training_data)
    if y.nunique() < 2:
        raise ValueError("Training data contains only one target class. Increase the date range.")

    split_index = int(len(X) * (1 - test_size))
    if split_index <= 0 or split_index >= len(X):
        raise ValueError("Invalid test_size for time-based split.")

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    train_period = training_data.iloc[:split_index]["observation_time"]
    test_period = training_data.iloc[split_index:]["observation_time"]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError(
            "Time-based split produced a train/test segment with only one target class. "
            "Increase the historical date range or adjust the split."
        )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    class_counts = y.value_counts().sort_index().to_dict()
    dataset_summary = {
        "total_rows": int(len(training_data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "rain_rows": int(class_counts.get(1, 0)),
        "no_rain_rows": int(class_counts.get(0, 0)),
        "rain_ratio": round(float(class_counts.get(1, 0) / len(training_data)), 4),
        "no_rain_ratio": round(float(class_counts.get(0, 0) / len(training_data)), 4),
        "observation_start": str(training_data["observation_time"].min()),
        "observation_end": str(training_data["observation_time"].max()),
        "train_observation_start": str(train_period.min()),
        "train_observation_end": str(train_period.max()),
        "test_observation_start": str(test_period.min()),
        "test_observation_end": str(test_period.max()),
        "data_source": "historical_only",
        "split_strategy": "time_based",
    }
    metrics_summary = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    ensure_artifact_dir()
    artifact = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "model_name": "RandomForestClassifier",
        "target_definition": "precipitation > 0",
        "dataset_summary": dataset_summary,
        "metrics_summary": metrics_summary,
    }
    joblib.dump(artifact, model_path)

    metrics_path = model_path.replace(".joblib", "_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(
            {
                "dataset_summary": dataset_summary,
                "metrics_summary": metrics_summary,
                "classification_report": report,
            },
            metrics_file,
            indent=2,
        )

    print(f"Model saved to {model_path}")
    print(
        "Metrics: "
        f"accuracy={accuracy:.4f}, precision={precision:.4f}, "
        f"recall={recall:.4f}, f1={f1:.4f}"
    )
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the rain prediction model.")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()

    train_model(
        model_path=args.model_path,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
