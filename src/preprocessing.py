import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Define columns
NUMERICAL_COLS = [
    "age", "length_of_stay", "medication_count", "previous_admissions",
    "bmi", "chronic_disease_count", "emergency_visits",
    "prior_admission_frequency", "utilization_index", "medication_density"
]

CATEGORICAL_COLS = [
    "gender", "race", "marital_status", "admission_type", 
    "admission_source", "discharge_disposition", "primary_diagnosis", 
    "secondary_diagnosis", "insurance_type", "coverage_status"
]

BINARY_COLS = [
    "diabetes", "hypertension", "heart_disease", 
    "is_elderly", "multi_morbidity", "high_risk_primary_diagnosis"
]

def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer for preprocessing numerical and categorical features.
    """
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
            # Pass through binaries without scaling/encoding
            ("bin", "passthrough", BINARY_COLS)
        ]
    )
    
    return preprocessor

def save_pipeline(pipeline, file_path: str):
    """Saves a fitted preprocessing pipeline to disk."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(pipeline, file_path)
    print(f"Saved preprocessing pipeline to {file_path}")

def load_pipeline(file_path: str):
    """Loads a preprocessing pipeline from disk."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Pipeline file not found: {file_path}")
    return joblib.load(file_path)
