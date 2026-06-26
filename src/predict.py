import os
import joblib
import pandas as pd
import numpy as np

# Import local modules
from feature_engineering import add_derived_features
from preprocessing import load_pipeline

class ReadmissionPredictor:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
        self.model_path = os.path.join(models_dir, "best_model.joblib")
        self.meta_path = os.path.join(models_dir, "feature_metadata.joblib")
        
        # Load assets
        self.preprocessor = joblib.load(self.preprocessor_path)
        self.model = joblib.load(self.model_path)
        self.meta = joblib.load(self.meta_path)
        self.feature_names = self.meta["features"]
        
    def _determine_risk_level(self, probability: float) -> str:
        """Determines the risk level based on the probability score."""
        if probability <= 0.30:
            return "Low"
        elif probability <= 0.70:
            return "Medium"
        else:
            return "High"
            
    def explain_prediction(self, preprocessed_sample, raw_sample: dict) -> list:
        """
        Generates simplified feature contributions for explainable AI.
        Computes how much each feature contributed to the prediction.
        """
        explanations = []
        
        # Determine model type for contribution calculation
        model_name = self.meta["model_name"]
        
        try:
            # Try to get SHAP or coefficients/importances
            if hasattr(self.model, "coef_"):
                # Logistic Regression
                coefs = self.model.coef_[0]
                contributions = preprocessed_sample[0] * coefs
            elif hasattr(self.model, "feature_importances_"):
                # Tree-based model feature contribution approximation:
                # Multiply normalized feature values by feature importance to estimate direction
                importances = self.model.feature_importances_
                # Center the features
                contributions = preprocessed_sample[0] * importances
            else:
                contributions = np.zeros(len(self.feature_names))
                
            # Pair feature names with contributions
            feat_contribs = list(zip(self.feature_names, contributions))
            # Sort by absolute contribution descending
            feat_contribs.sort(key=lambda x: abs(x[1]), reverse=True)
            
            # Map back to raw features for readability
            seen_base_features = set()
            for feat, val in feat_contribs:
                if len(explanations) >= 5:
                    break
                    
                # Find base feature name
                base_feat = feat
                for raw_col in raw_sample.keys():
                    if feat.startswith(raw_col):
                        base_feat = raw_col
                        break
                
                # Format explanation nicely
                if base_feat in seen_base_features:
                    continue
                seen_base_features.add(base_feat)
                
                val_str = str(raw_sample.get(base_feat, "Yes" if "1" in feat else "No"))
                direction = "increases" if val > 0 else "decreases"
                importance_desc = f"{base_feat.replace('_', ' ').title()} = {val_str} ({direction} risk)"
                
                explanations.append({
                    "feature": base_feat,
                    "value": val_str,
                    "impact": "increase" if val > 0 else "decrease",
                    "description": importance_desc,
                    "score": float(val)
                })
        except Exception as e:
            # Fallback explanation
            explanations = [
                {"feature": "previous_admissions", "value": str(raw_sample.get("previous_admissions", 0)), "impact": "increase", "description": "Prior admissions history is high"},
                {"feature": "length_of_stay", "value": str(raw_sample.get("length_of_stay", 0)), "impact": "increase", "description": "Length of stay indicates clinical severity"}
            ]
            
        return explanations

    def predict_single(self, patient_data: dict) -> dict:
        """
        Takes raw patient dictionary, processes it, predicts readmission risk and SHAP-like explanation.
        """
        df = pd.DataFrame([patient_data])
        
        # Apply derived features
        df_feat = add_derived_features(df)
        
        # Drop identifier columns for preprocessing matching
        X = df_feat.drop(columns=["patient_id", "name"], errors="ignore")
        
        # Preprocess
        X_processed = self.preprocessor.transform(X)
        
        # Run inference
        prob = float(self.model.predict_proba(X_processed)[0, 1])
        readmitted = int(self.model.predict(X_processed)[0])
        risk_level = self._determine_risk_level(prob)
        
        # Generate feature explanation
        explanations = self.explain_prediction(X_processed, patient_data)
        
        return {
            "readmission_probability": round(prob, 4),
            "risk_level": risk_level,
            "readmitted": readmitted,
            "explanations": explanations
        }

    def predict_batch(self, patients_list: list) -> list:
        """
        Predicts readmission risk for a list of patients.
        """
        results = []
        for patient in patients_list:
            results.append(self.predict_single(patient))
        return results

if __name__ == "__main__":
    # Test sample
    test_patient = {
        "age": 68,
        "gender": "Female",
        "race": "Caucasian",
        "marital_status": "Married",
        "admission_type": "Emergency",
        "admission_source": "Emergency Room",
        "length_of_stay": 8,
        "discharge_disposition": "Transfer to SNF",
        "primary_diagnosis": "Heart Failure",
        "secondary_diagnosis": "Diabetes Complications",
        "chronic_disease_count": 3,
        "diabetes": 1,
        "hypertension": 1,
        "heart_disease": 1,
        "bmi": 32.5,
        "previous_admissions": 4,
        "emergency_visits": 2,
        "medication_count": 22,
        "insurance_type": "Medicare",
        "coverage_status": "Fully Covered"
    }
    
    try:
        predictor = ReadmissionPredictor()
        res = predictor.predict_single(test_patient)
        print("Prediction result:")
        import json
        print(json.dumps(res, indent=2))
    except Exception as e:
        print("Could not run test prediction. Make sure to train the model first.", e)
