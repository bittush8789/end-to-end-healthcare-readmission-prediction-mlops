import pandas as pd
import numpy as np

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies feature engineering to raw patient data to extract derived features.
    """
    df = df.copy()
    
    # 1. Prior Admission Frequency (admissions per unit of age above adulthood)
    # Using age-17 as denominator to avoid division by zero or negative values
    denominator = (df["age"] - 17).clip(lower=1)
    df["prior_admission_frequency"] = df["previous_admissions"] / denominator
    
    # 2. Total Healthcare Utilization Index
    df["utilization_index"] = df["previous_admissions"] + df["emergency_visits"]
    
    # 3. High Risk Clinical Indicators
    df["is_elderly"] = (df["age"] >= 65).astype(int)
    
    # Medication density: meds per length of stay
    df["medication_density"] = df["medication_count"] / df["length_of_stay"].clip(lower=1)
    
    # Multi-morbidity indicator
    df["multi_morbidity"] = (df["chronic_disease_count"] >= 3).astype(int)
    
    # High risk diagnosis indicator
    high_risk_diags = ["Heart Failure", "Sepsis", "Stroke", "Myocardial Infarction"]
    df["high_risk_primary_diagnosis"] = df["primary_diagnosis"].isin(high_risk_diags).astype(int)
    
    return df

if __name__ == "__main__":
    # Small test
    test_df = pd.DataFrame({
        "age": [70, 45],
        "previous_admissions": [4, 0],
        "emergency_visits": [2, 1],
        "medication_count": [25, 10],
        "length_of_stay": [5, 2],
        "chronic_disease_count": [4, 1],
        "primary_diagnosis": ["Heart Failure", "Pneumonia"]
    })
    fe_df = add_derived_features(test_df)
    print("Derived features columns:", list(fe_df.columns))
    print(fe_df.head())
