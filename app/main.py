from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Carbon Footprint Estimation API",
    description="Predicts supply chain shipment carbon emissions (kgCO₂e) using a trained ML pipeline.",
    version="1.0.0",
)

MODEL_PATH = r"D:\Study Folder\Ayush ahirrao study Folder\Carbon Footprint Estimation API for Supply Chain\models\carbon_model.joblib"
model_pipeline = joblib.load(MODEL_PATH)


class ShipmentInput(BaseModel):
    Vehicle_Type: Literal[
        "Cargo Bicycle",
        "Diesel Van (Euro 4)",
        "Diesel Van (Euro 6)",
        "Drone Delivery",
        "Electric Van (EV)",
        "Heavy Truck",
        "Motorcycle (Courier)",
    ] = Field(..., examples=["Heavy Truck"])

    Route_Type: Literal[
        "Inter-City",
        "Inter-District",
        "Mixed Route",
        "Urban Last Mile",
    ] = Field(..., examples=["Inter-City"])

    Traffic_Conditions: Literal[
        "High",
        "Low",
        "Normal",
        "Severe Congestion",
    ] = Field(..., examples=["Normal"])

    Distance_KM: float = Field(..., gt=0, examples=[156.5])
    Package_Weight_KG: float = Field(..., gt=0, examples=[1792.6])


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Carbon Footprint Estimation API is running.",
        "docs_url": "/docs",
    }


@app.post("/predict")
def predict_emission(data: ShipmentInput):
    try:
        input_df = pd.DataFrame([data.model_dump()])
        prediction = model_pipeline.predict(input_df)[0]

        return {
            "carbon_emission_kgCO2e": round(float(prediction), 3),
            "input_received": data.model_dump(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")