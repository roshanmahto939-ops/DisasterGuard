from pathlib import Path
from math import radians, sin, cos, sqrt, atan2

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "weather_anomaly_model.joblib"

FEATURES = [
    "temperature_2m_max",
    "precipitation_sum",
    "wind_speed_10m_max"
]

MAX_DISTANCE_KM = 50


app = FastAPI(
    title="DisasterGuard ML Service",
    description="Historical weather anomaly analysis service",
    version="1.0.0"
)


def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


artifact = load_model()


class WeatherSample(BaseModel):

    date: str

    temperature_2m_max: float = Field(
        ge=-100,
        le=100
    )

    precipitation_sum: float = Field(
        ge=0,
        le=2000
    )

    wind_speed_10m_max: float = Field(
        ge=0,
        le=500
    )

    latitude: float = Field(
        ge=-90,
        le=90
    )

    longitude: float = Field(
        ge=-180,
        le=180
    )


class AnalyzeRequest(BaseModel):

    samples: list[WeatherSample] = Field(
        min_length=1,
        max_length=7
    )


def haversine_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371

    lat1 = radians(lat1)
    lon1 = radians(lon1)

    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2)
        * sin(dlon / 2) ** 2
    )

    return 2 * earth_radius * atan2(
        sqrt(a),
        sqrt(1 - a)
    )


@app.get("/")
def home():

    return {
        "success": True,
        "message": "DisasterGuard ML Service Running"
    }


@app.get("/health")
def health():

    return {
        "success": True,
        "model_loaded": artifact is not None
    }


@app.post("/analyze")
def analyze_weather(request: AnalyzeRequest):

    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="ML model not trained. Run train.py first."
        )

    metadata_path = BASE_DIR / "data" / "location.json"

    import json

    with open(metadata_path, "r", encoding="utf-8") as file:
        location_metadata = json.load(file)

    baseline = location_metadata["location"]

    results = []

    for sample in request.samples:

        distance = haversine_distance(
            sample.latitude,
            sample.longitude,
            baseline["latitude"],
            baseline["longitude"]
        )

        if distance > MAX_DISTANCE_KM:
            raise HTTPException(
                status_code=422,
                detail=(
                    "The requested location is outside the "
                    "trained model's 50 km baseline area. "
                    "Train a separate model for this location."
                )
            )

        row = {
            feature: getattr(sample, feature)
            for feature in FEATURES
        }

        X = pd.DataFrame(
            [row],
            columns=FEATURES
        )

        score = float(
            artifact["model"].decision_function(X)[0]
        )

        reference_scores = artifact["reference_scores"]

        # Convert normality score to an empirical
        # anomaly percentile using reference observations.
        normality_percentile = (
            np.searchsorted(
                reference_scores,
                score,
                side="right"
            ) / len(reference_scores)
        ) * 100

        anomaly_percentile = round(
            100 - normality_percentile,
            1
        )

        if anomaly_percentile >= 95:
            classification = "Highly unusual pattern"

        elif anomaly_percentile >= 90:
            classification = "Unusual pattern"

        else:
            classification = "Within historical range"

        results.append({
            "date": sample.date,
            "classification": classification,
            "anomaly_percentile": anomaly_percentile,
            "temperature_2m_max": sample.temperature_2m_max,
            "precipitation_sum": sample.precipitation_sum,
            "wind_speed_10m_max": sample.wind_speed_10m_max
        })

    return {
        "success": True,
        "model": "IsolationForest",
        "baseline_location": baseline,
        "results": results,
        "notice": (
            "Anomaly percentiles represent unusualness relative "
            "to the historical reference data. They are not "
            "disaster probabilities or official warnings."
        )
    }