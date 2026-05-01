from src.weather_batch.core.db import get_engine, init_db


def main() -> None:
    init_db(get_engine())
    print("Database schema is ready.")


if __name__ == "__main__":
    main()
