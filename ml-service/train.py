import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

CSV_PATH = DATA_DIR / "weather_history.csv"
LOCATION_PATH = DATA_DIR / "location.json"

MODEL_PATH = MODEL_DIR / "weather_anomaly_model.joblib"

FEATURES = [
    "temperature_2m_max",
    "precipitation_sum",
    "wind_speed_10m_max"
]


def train_model():

    if not CSV_PATH.exists() or not LOCATION_PATH.exists():
        raise FileNotFoundError(
            "Run download_data.py before training the model."
        )

    df = pd.read_csv(CSV_PATH)

    df["time"] = pd.to_datetime(df["time"])

    df = df.sort_values("time")

    df[FEATURES] = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.dropna(subset=FEATURES)

    if len(df) < 180:
        raise ValueError(
            "At least 180 valid records are required."
        )

    X = df[FEATURES].astype(float)

    # Temporal split: earlier records for training,
    # later records for reference calibration.
    split_index = int(len(X) * 0.80)

    X_train = X.iloc[:split_index]
    X_reference = X.iloc[split_index:]

    if len(X_train) < 100 or len(X_reference) < 30:
        raise ValueError("Insufficient training or reference data.")

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42
    )

    model.fit(X_train)

    # Higher score means more normal.
    reference_scores = model.decision_function(
        X_reference
    )

    if not np.isfinite(reference_scores).all():
        raise ValueError("Invalid model reference scores.")

    with open(LOCATION_PATH, "r", encoding="utf-8") as file:
        location_metadata = json.load(file)

    artifact = {
        "model": model,
        "reference_scores": np.sort(reference_scores),
        "features": FEATURES
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nModel training completed")
    print("Training records:", len(X_train))
    print("Reference records:", len(X_reference))
    print("Location:", location_metadata["location"]["name"])
    print("Model saved:", MODEL_PATH)


if __name__ == "__main__":
    train_model()