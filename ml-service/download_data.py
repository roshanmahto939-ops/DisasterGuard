import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

FEATURES = [
    "temperature_2m_max",
    "precipitation_sum",
    "wind_speed_10m_max"
]


def get_location(city):
    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city,
        "count": 5,
        "language": "en",
        "countryCode": "IN"
    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    results = response.json().get("results", [])

    if not results:
        raise ValueError(f"Location not found: {city}")

    location = results[0]

    return {
        "name": location["name"],
        "state": location.get("admin1", ""),
        "country": location.get("country", ""),
        "latitude": location["latitude"],
        "longitude": location["longitude"]
    }


def download_weather(location):
    url = "https://archive-api.open-meteo.com/v1/archive"

    end_date = date.today() - timedelta(days=7)
    start_date = date(end_date.year - 5, 1, 1)

    params = {
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(FEATURES),
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(
        url,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    if "daily" not in result:
        raise ValueError("Historical weather data unavailable")

    df = pd.DataFrame(result["daily"])

    df["time"] = pd.to_datetime(df["time"])

    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df = df.dropna(subset=FEATURES)
    df = df.sort_values("time")

    if len(df) < 180:
        raise ValueError(
            "Not enough historical records. At least 180 are required."
        )

    csv_path = DATA_DIR / "weather_history.csv"

    df.to_csv(csv_path, index=False)

    metadata = {
        "location": location,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "records": len(df),
        "features": FEATURES
    }

    metadata_path = DATA_DIR / "location.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("Historical data downloaded successfully")
    print("Location:", location["name"])
    print("Records:", len(df))
    print("Saved:", csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--city",
        default="Bhagalpur",
        help="Indian city for historical weather data"
    )

    args = parser.parse_args()

    try:
        location = get_location(args.city)
        download_weather(location)

    except (requests.RequestException, ValueError) as error:
        print("Data download failed:", error)
        raise SystemExit(1)