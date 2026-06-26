import os
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from typing import List
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from pipeline.prediction_pipeline import PredictionPipeline, CustomData
from utils import read_yaml

app = FastAPI(
    title="Diabetes Prediction API",
    description="MLOps FastAPI backend for predicting diabetes using clinical parameters",
    version="1.0.0"
)

# Prometheus metrics
PREDICTION_COUNT = Counter("diabetes_predictions_total", "Total count of diabetes predictions", ["outcome"])
INFERENCE_LATENCY = Histogram("diabetes_inference_latency_seconds", "Inference latency in seconds")

# Static files and routes
# Ensure frontend directory exists
os.makedirs("frontend", exist_ok=True)

class PatientFeatures(BaseModel):
    Pregnancies: int = Field(..., ge=0, description="Pregnancies count")
    Glucose: float = Field(..., ge=0, description="Glucose concentration")
    BloodPressure: float = Field(..., ge=0, description="Blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, description="Skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, description="Serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, description="BMI value")
    DiabetesPedigreeFunction: float = Field(..., ge=0, description="Diabetes pedigree function")
    Age: int = Field(..., ge=0, description="Age in years")

class BatchRequest(BaseModel):
    patients: List[PatientFeatures]

@app.get("/health")
def health_check():
    """Returns the health status of the application and paths existence verification."""
    try:
        params = read_yaml("params.yaml")
        model_path = params["model_trainer"]["model_obj_file_path"]
        preprocessor_path = params["data_transformation"]["preprocessor_obj_file_path"]
        
        model_exists = os.path.exists(model_path)
        preprocessor_exists = os.path.exists(preprocessor_path)
        
        status = "healthy" if (model_exists and preprocessor_exists) else "degraded"
        
        return {
            "status": status,
            "components": {
                "model_loaded": model_exists,
                "preprocessor_loaded": preprocessor_exists
            }
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

@app.get("/metrics")
def metrics():
    """Exposes prometheus metrics or custom metrics for dashboard updates."""
    # Return both Prometheus formatted metrics for scrapers
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/dashboard-metrics")
def get_dashboard_metrics():
    """Returns custom evaluation and status metrics in JSON format for the frontend dashboard."""
    try:
        metrics_file = os.path.join("artifacts", "metrics.json")
        validation_file = os.path.join("artifacts", "validation_report.yaml")
        
        metrics_data = {}
        if os.path.exists(metrics_file):
            with open(metrics_file, "r") as f:
                import json
                metrics_data = json.load(f)
                
        validation_data = {}
        if os.path.exists(validation_file):
            validation_data = read_yaml(validation_file)

        return {
            "model_performance": metrics_data,
            "data_validation": {
                "status": validation_data.get("validation_status", False),
                "total_rows": validation_data.get("number_of_rows", 0),
                "errors": validation_data.get("errors", [])
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
def predict_single(patient: PatientFeatures):
    """Predicts diabetes outcome for a single patient."""
    try:
        custom_data = CustomData(
            pregnancies=patient.Pregnancies,
            glucose=patient.Glucose,
            blood_pressure=patient.BloodPressure,
            skin_thickness=patient.SkinThickness,
            insulin=patient.Insulin,
            bmi=patient.BMI,
            diabetes_pedigree_function=patient.DiabetesPedigreeFunction,
            age=patient.Age
        )
        
        df = custom_data.get_data_as_data_frame()
        pipeline = PredictionPipeline()
        
        with INFERENCE_LATENCY.time():
            pred, prob = pipeline.predict(df)
            
        outcome = int(pred[0])
        probability = float(prob[0])
        
        # Track metric counts
        PREDICTION_COUNT.labels(outcome=str(outcome)).inc()
        
        return {
            "prediction": outcome,
            "probability": probability,
            "result": "Diabetic" if outcome == 1 else "Non-Diabetic",
            "message": "Prediction succeeded"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-predict")
def predict_batch(payload: BatchRequest):
    """Predicts diabetes outcome for a list of patients."""
    try:
        if not payload.patients:
            raise HTTPException(status_code=400, detail="Patients list is empty")
            
        # Convert list of models to DataFrame
        data_dict = {
            "Pregnancies": [],
            "Glucose": [],
            "BloodPressure": [],
            "SkinThickness": [],
            "Insulin": [],
            "BMI": [],
            "DiabetesPedigreeFunction": [],
            "Age": []
        }
        
        for p in payload.patients:
            data_dict["Pregnancies"].append(p.Pregnancies)
            data_dict["Glucose"].append(p.Glucose)
            data_dict["BloodPressure"].append(p.BloodPressure)
            data_dict["SkinThickness"].append(p.SkinThickness)
            data_dict["Insulin"].append(p.Insulin)
            data_dict["BMI"].append(p.BMI)
            data_dict["DiabetesPedigreeFunction"].append(p.DiabetesPedigreeFunction)
            data_dict["Age"].append(p.Age)
            
        df = pd.DataFrame(data_dict)
        pipeline = PredictionPipeline()
        
        with INFERENCE_LATENCY.time():
            preds, probs = pipeline.predict(df)
            
        results = []
        for i, (pred, prob) in enumerate(zip(preds, probs)):
            outcome = int(pred)
            probability = float(prob)
            PREDICTION_COUNT.labels(outcome=str(outcome)).inc()
            results.append({
                "index": i,
                "prediction": outcome,
                "probability": probability,
                "result": "Diabetic" if outcome == 1 else "Non-Diabetic"
            })
            
        return {
            "batch_size": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serving web pages
@app.get("/")
def get_index():
    return FileResponse(os.path.join("frontend", "index.html"))

@app.get("/about")
def get_about():
    return FileResponse(os.path.join("frontend", "about.html"))

# Static resources mapping
app.mount("/static", StaticFiles(directory="frontend"), name="static")
