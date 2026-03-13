import os
import sys

# Fix path: pkl files are in the parent directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd

# Load saved model files from parent directory
try:
    with open(os.path.join(BASE_DIR, 'best_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'label_encoders.pkl'), 'rb') as f:
        label_encoders = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'feature_names.pkl'), 'rb') as f:
        feature_names = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'optimal_threshold.pkl'), 'rb') as f:
        optimal_threshold = pickle.load(f)
    print("Model files loaded!")
    print(f"Features: {feature_names}")
    print(f"Threshold: {optimal_threshold:.4f}")
except FileNotFoundError as e:
    print(f"ERROR: {e}")
    print("Run the notebook first to generate .pkl files!")
    raise

app = FastAPI(
    title="Insurance Fraud Detection API",
    description="Predicts whether an insurance claim is fraudulent",
    version="1.0.0"
)

class ClaimInput(BaseModel):
    policy_state: str
    policy_deductible: int
    policy_annual_premium: float
    insured_age: int
    insured_sex: str
    insured_education_level: str
    insured_occupation: str
    insured_hobbies: str
    incident_type: str
    collision_type: str
    incident_severity: str
    authorities_contacted: str
    incident_state: str
    incident_hour_of_the_day: int
    number_of_vehicles_involved: int
    bodily_injuries: int
    witnesses: int
    police_report_available: str
    claim_amount: float
    total_claim_amount: float
    incident_month: int
    incident_day_of_week: int

    class Config:
        json_schema_extra = {
            "example": {
                "policy_state": "GA",
                "policy_deductible": 500,
                "policy_annual_premium": 1200.50,
                "insured_age": 35,
                "insured_sex": "MALE",
                "insured_education_level": "College",
                "insured_occupation": "Sales",
                "insured_hobbies": "chess",
                "incident_type": "Multi-vehicle Collision",
                "collision_type": "Front",
                "incident_severity": "Total Loss",
                "authorities_contacted": "Nobody",
                "incident_state": "FL",
                "incident_hour_of_the_day": 2,
                "number_of_vehicles_involved": 2,
                "bodily_injuries": 1,
                "witnesses": 0,
                "police_report_available": "No",
                "claim_amount": 15000.0,
                "total_claim_amount": 20000.0,
                "incident_month": 6,
                "incident_day_of_week": 3
            }
        }


@app.get("/")
def root():
    return {
        "message": "Insurance Fraud Detection API",
        "endpoints": {
            "/predict": "POST - Send claim data to get fraud prediction",
            "/docs": "GET - Interactive API documentation"
        }
    }


@app.post("/predict")
def predict_fraud(claim: ClaimInput):
    try:
        input_data = claim.dict()

        # Feature Engineering (same as notebook)
        input_data['claim_diff'] = input_data['total_claim_amount'] - input_data['claim_amount']
        input_data['claim_ratio'] = input_data['claim_amount'] / (input_data['total_claim_amount'] + 1)
        input_data['no_authority'] = 1 if input_data['authorities_contacted'] == 'Nobody' else 0
        input_data['is_total_loss'] = 1 if input_data['incident_severity'] == 'Total Loss' else 0
        input_data['low_witnesses'] = 1 if input_data['witnesses'] <= 1 else 0
        input_data['is_night'] = 1 if (input_data['incident_hour_of_the_day'] >= 22 or input_data['incident_hour_of_the_day'] <= 5) else 0
        input_data['premium_deductible_ratio'] = input_data['policy_annual_premium'] / (input_data['policy_deductible'] + 1)

        # Label Encoding
        for col, le in label_encoders.items():
            if col in input_data:
                val = str(input_data[col])
                if val in le.classes_:
                    input_data[col] = le.transform([val])[0]
                else:
                    input_data[col] = 0

        # Build feature array in correct order
        features = [input_data.get(f, 0) for f in feature_names]
        features_array = np.array(features).reshape(1, -1)

        # Scale
        features_scaled = scaler.transform(features_array)

        # Predict with optimal threshold
        probability = model.predict_proba(features_scaled)[0][1]
        prediction = 1 if probability >= optimal_threshold else 0

        return {
            "prediction": "FRAUD" if prediction == 1 else "NOT FRAUD",
            "fraud_probability": round(float(probability), 4),
            "threshold_used": round(float(optimal_threshold), 4),
            "confidence": round(float(max(probability, 1 - probability)) * 100, 1)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")


@app.get("/model-info")
def model_info():
    return {
        "model_type": type(model).__name__,
        "optimal_threshold": round(float(optimal_threshold), 4),
        "features_count": len(feature_names),
        "features": feature_names
    }
