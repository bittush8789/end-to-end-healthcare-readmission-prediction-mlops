import os
import random
import uuid
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(num_records: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a clinically realistic synthetic dataset for healthcare patient readmissions.
    """
    np.random.seed(seed)
    random.seed(seed)
    
    # Categories definition
    genders = ["Male", "Female", "Other"]
    races = ["Caucasian", "African American", "Asian", "Hispanic", "Other"]
    marital_statuses = ["Married", "Single", "Divorced", "Widowed", "Separated"]
    admission_types = ["Emergency", "Urgent", "Elective", "Newborn", "Trauma Center"]
    admission_sources = ["Emergency Room", "Physician Referral", "Clinic Referral", "Transfer from Hospital"]
    discharge_dispositions = ["Discharged to Home", "Discharged to Home Health Care", "Transfer to SNF", "Left AMA"]
    diagnoses = ["Heart Failure", "Pneumonia", "COPD", "Diabetes Complications", "Sepsis", "Stroke", "Myocardial Infarction"]
    insurance_types = ["Medicare", "Medicaid", "Private", "Self-Pay"]
    coverage_statuses = ["Fully Covered", "Partially Covered", "Uncovered"]
    
    data = []
    
    # Generate records
    for i in range(num_records):
        patient_id = f"PAT-{100000 + i}"
        name = f"Patient {100 + i}"
        age = int(np.clip(np.random.normal(62, 15), 18, 95))
        gender = np.random.choice(genders, p=[0.48, 0.50, 0.02])
        race = np.random.choice(races, p=[0.70, 0.15, 0.05, 0.08, 0.02])
        marital_status = np.random.choice(marital_statuses, p=[0.50, 0.25, 0.13, 0.10, 0.02])
        
        admission_type = np.random.choice(admission_types, p=[0.55, 0.20, 0.15, 0.05, 0.05])
        admission_source = np.random.choice(admission_sources, p=[0.60, 0.25, 0.10, 0.05])
        discharge_disposition = np.random.choice(discharge_dispositions, p=[0.65, 0.20, 0.12, 0.03])
        
        primary_diag = np.random.choice(diagnoses)
        secondary_diag = np.random.choice(diagnoses)
        
        # Clinical indicators
        diabetes = int(np.random.choice([0, 1], p=[0.70, 0.30]))
        hypertension = int(np.random.choice([0, 1], p=[0.60, 0.40]))
        heart_disease = int(np.random.choice([0, 1], p=[0.80, 0.20]))
        chronic_disease_count = int(diabetes + hypertension + heart_disease + np.random.randint(0, 3))
        
        bmi = float(np.clip(np.random.normal(28, 6), 15, 50))
        
        # Hospital utilization
        previous_admissions = int(np.random.negative_binomial(0.5, 0.3)) if np.random.rand() > 0.3 else 0
        emergency_visits = int(np.random.negative_binomial(0.3, 0.4)) if np.random.rand() > 0.4 else 0
        
        length_of_stay = int(np.clip(np.random.normal(4 + 0.5 * chronic_disease_count + 0.8 * previous_admissions, 3), 1, 20))
        medication_count = int(np.clip(np.random.normal(10 + 1.2 * length_of_stay + 1.5 * chronic_disease_count, 5), 3, 50))
        
        # Financial
        insurance_type = np.random.choice(insurance_types, p=[0.45, 0.20, 0.30, 0.05])
        coverage_status = np.random.choice(coverage_statuses, p=[0.60, 0.30, 0.10])
        
        # Compute Readmission probability using a simulated logistic function
        # High previous admissions, high emergency visits, higher age, longer length of stay,
        # chronic diseases, and discharge to Skilled Nursing Facility (SNF) increase risk.
        z = -2.5
        z += 0.015 * (age - 60)
        z += 0.12 * length_of_stay
        z += 0.45 * previous_admissions
        z += 0.35 * emergency_visits
        z += 0.30 * chronic_disease_count
        z += 0.25 * diabetes
        z += 0.20 * heart_disease
        if discharge_disposition == "Transfer to SNF":
            z += 0.5
        if admission_type == "Emergency":
            z += 0.3
        
        # Sigmoid function
        prob = 1 / (1 + np.exp(-z))
        
        # Target variable
        readmitted = int(np.random.binomial(1, prob))
        
        record = {
            "patient_id": patient_id,
            "name": name,
            "age": age,
            "gender": gender,
            "race": race,
            "marital_status": marital_status,
            "admission_type": admission_type,
            "admission_source": admission_source,
            "length_of_stay": length_of_stay,
            "discharge_disposition": discharge_disposition,
            "primary_diagnosis": primary_diag,
            "secondary_diagnosis": secondary_diag,
            "chronic_disease_count": chronic_disease_count,
            "diabetes": diabetes,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "bmi": round(bmi, 2),
            "previous_admissions": previous_admissions,
            "emergency_visits": emergency_visits,
            "medication_count": medication_count,
            "insurance_type": insurance_type,
            "coverage_status": coverage_status,
            "readmitted": readmitted
        }
        data.append(record)
        
    return pd.DataFrame(data)

def main():
    print("Generating synthetic patient readmission dataset...")
    df = generate_synthetic_data(1200)
    
    # Save raw data
    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    out_path = os.path.join(raw_dir, "patients.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} records and saved to {out_path}")
    print(f"Class distribution:\n{df['readmitted'].value_counts(normalize=True)}")

if __name__ == "__main__":
    main()
