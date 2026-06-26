import os
import sys
import pytest
import pandas as pd
from fastapi.testclient import TestClient

# Adjust paths to import local packages
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from src.ingestion import generate_synthetic_data
from src.feature_engineering import add_derived_features
from api.app import app

client = TestClient(app)

def test_generate_synthetic_data():
    """Verify raw dataset generation properties."""
    df = generate_synthetic_data(num_records=50, seed=42)
    assert len(df) == 50
    assert "readmitted" in df.columns
    assert "patient_id" in df.columns
    assert df["readmitted"].nunique() <= 2

def test_add_derived_features():
    """Verify calculated derived features exist and are populated."""
    test_df = pd.DataFrame({
        "age": [72, 35],
        "previous_admissions": [3, 0],
        "emergency_visits": [1, 0],
        "medication_count": [20, 8],
        "length_of_stay": [6, 2],
        "chronic_disease_count": [3, 0],
        "primary_diagnosis": ["Heart Failure", "Pneumonia"]
    })
    fe_df = add_derived_features(test_df)
    assert "prior_admission_frequency" in fe_df.columns
    assert "utilization_index" in fe_df.columns
    assert "is_elderly" in fe_df.columns
    assert "medication_density" in fe_df.columns
    
    # Check Elderly flag calculation (72 -> 1, 35 -> 0)
    assert fe_df.loc[0, "is_elderly"] == 1
    assert fe_df.loc[1, "is_elderly"] == 0

def test_health_check_endpoint():
    """Verify the backend health check works without authentication."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data

def test_public_prediction_endpoint():
    """Verify that predictions can be made without authentication headers."""
    payload = {
        "demographics": {
            "patient_id": "PAT-99901",
            "name": "Jane Doe",
            "age": 67,
            "gender": "Female",
            "race": "Caucasian",
            "marital_status": "Married"
        },
        "admission": {
            "admission_type": "Emergency",
            "admission_source": "Emergency Room",
            "length_of_stay": 4,
            "discharge_disposition": "Discharged to Home"
        },
        "clinical": {
            "primary_diagnosis": "Heart Failure",
            "secondary_diagnosis": "COPD",
            "chronic_disease_count": 2,
            "diabetes": 1,
            "hypertension": 1,
            "heart_disease": 0,
            "bmi": 28.5
        },
        "utilization": {
            "previous_admissions": 1,
            "emergency_visits": 0,
            "medication_count": 15
        },
        "financial": {
            "insurance_type": "Medicare",
            "coverage_status": "Fully Covered"
        }
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "readmission_probability" in data
    assert "risk_level" in data
    assert "explanations" in data

