import os
import sys
import pytest
import pandas as pd
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from api import app
from src.components.data_validation import DataValidation


client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()

def test_prediction_endpoint():
    payload = {
        "Pregnancies": 2,
        "Glucose": 110,
        "BloodPressure": 70,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 25.5,
        "DiabetesPedigreeFunction": 0.35,
        "Age": 28
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "probability" in data
    assert "result" in data

def test_data_validation():
    # Write a small test dataframe
    test_csv_path = "artifacts/test_temp.csv"
    df = pd.DataFrame({
        "Pregnancies": [1],
        "Glucose": [120],
        "BloodPressure": [80],
        "SkinThickness": [20],
        "Insulin": [80],
        "BMI": [32.0],
        "DiabetesPedigreeFunction": [0.5],
        "Age": [33],
        "Outcome": [0]
    })
    df.to_csv(test_csv_path, index=False)

    validator = DataValidation()
    status = validator.validate_dataset(test_csv_path)
    assert status is True

    # Clean up
    if os.path.exists(test_csv_path):
        os.remove(test_csv_path)
