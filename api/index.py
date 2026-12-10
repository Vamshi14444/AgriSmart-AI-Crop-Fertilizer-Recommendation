from pathlib import Path
import json

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"

CROP_MODEL_PATH = MODELS_DIR / "crop_model.joblib"
CROP_METADATA_PATH = MODELS_DIR / "crop_metadata.json"

FERTILIZER_MODEL_PATH = MODELS_DIR / "fertilizer_model.joblib"
FERTILIZER_METADATA_PATH = MODELS_DIR / "fertilizer_metadata.json"


# --------------------------------------------------
# FASTAPI APP
# --------------------------------------------------

app = FastAPI(
    title="AgriSmart AI API",
    description="AI-based Crop and Fertilizer Recommendation System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

try:
    crop_model = joblib.load(CROP_MODEL_PATH)
    fertilizer_model = joblib.load(FERTILIZER_MODEL_PATH)

    with open(CROP_METADATA_PATH, "r") as file:
        crop_metadata = json.load(file)

    with open(FERTILIZER_METADATA_PATH, "r") as file:
        fertilizer_metadata = json.load(file)

except Exception as e:
    raise RuntimeError(f"Error loading ML models: {e}")


# --------------------------------------------------
# CROP INPUT MODEL
# --------------------------------------------------

class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "AgriSmart AI Backend is running",
        "status": "success"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "crop_model": "loaded",
        "fertilizer_model": "loaded"
    }


# --------------------------------------------------
# CROP PREDICTION
# --------------------------------------------------

@app.post("/api/crop/predict")
def predict_crop(data: CropInput):

    try:
        input_data = pd.DataFrame(
            [data.model_dump()],
            columns=[
                "N",
                "P",
                "K",
                "temperature",
                "humidity",
                "ph",
                "rainfall"
            ]
        )

        prediction = crop_model.predict(input_data)

        return {
            "success": True,
            "recommended_crop": str(prediction[0])
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Crop prediction failed: {str(e)}"
        )


# --------------------------------------------------
# FERTILIZER PREDICTION
# --------------------------------------------------

@app.post("/api/fertilizer/predict")
def predict_fertilizer(data: dict):

    try:
        # Expected fertilizer input columns
        feature_cols = [
            "Temperature",
            "Humidity",
            "Moisture",
            "Soil Type",
            "Crop Type",
            "N",
            "K",
            "P"
        ]

        input_data = pd.DataFrame([data])

        # Keep only the expected feature columns
        input_data = input_data[
            [col for col in feature_cols if col in input_data.columns]
        ]

        prediction = fertilizer_model.predict(input_data)

        return {
            "success": True,
            "recommended_fertilizer": str(prediction[0])
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Fertilizer prediction failed: {str(e)}"
        )
