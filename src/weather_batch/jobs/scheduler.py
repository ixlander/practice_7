from __future__ import annotations

import logging

from apscheduler.schedulers.blocking import BlockingScheduler

from src.weather_batch.core.config import SCHEDULER_INTERVAL_MINUTES
from src.weather_batch.pipelines.batch_predict import run_batch_prediction
from src.weather_batch.pipelines.ingest_data import run_forecast_ingestion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def scheduled_pipeline() -> None:
    logging.info("Starting scheduled ingestion + prediction run.")
    ingested = run_forecast_ingestion()
    logging.info("Ingestion finished with %s records.", ingested)
    predicted = run_batch_prediction()
    logging.info("Prediction finished with %s rows scored.", predicted)


def main() -> None:
    scheduler = BlockingScheduler()
    scheduler.add_job(
        scheduled_pipeline,
        trigger="interval",
        minutes=SCHEDULER_INTERVAL_MINUTES,
        max_instances=1,
    )

    scheduled_pipeline()
    logging.info(
        "Scheduler is running every %s minutes. Press Ctrl+C to stop.",
        SCHEDULER_INTERVAL_MINUTES,
    )
    scheduler.start()


if __name__ == "__main__":
    main()
