import os

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load model dan scaler
model = joblib.load("svm_pjk_adasyn_model.pkl")
scaler = joblib.load("scaler_pjk.pkl")


class DiabetesInput(BaseModel):
    pregnancies: float
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    dpf: float
    age: float


@app.get("/welcome")
def welcome():
    return {"message": "Welcome to the Diabetes Prediction API"}

@app.post("/predict")
def predict_diabetes(data: DiabetesInput):
    # Susun array 2D
    features = np.array(
        [
            [
                data.pregnancies,
                data.glucose,
                data.blood_pressure,
                data.skin_thickness,
                data.insulin,
                data.bmi,
                data.dpf,
                data.age,
            ]
        ]
    )

    # Scaling & Prediksi
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    return {"prediction": int(prediction[0]), "status": "success"}


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
