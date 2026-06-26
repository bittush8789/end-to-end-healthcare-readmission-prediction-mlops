import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm

# Import local modules
from ingestion import generate_synthetic_data
from feature_engineering import add_derived_features
from preprocessing import build_preprocessing_pipeline, save_pipeline, NUMERICAL_COLS, CATEGORICAL_COLS, BINARY_COLS

def get_tuning_grids():
    """
    Returns search grids for hyperparameter optimization of each model.
    """
    grids = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {
                "C": [0.01, 0.1, 1.0, 10.0],
                "penalty": ["l2"]
            }
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10]
            }
        ),
        "XGBoost": (
            xgb.XGBClassifier(random_state=42, eval_metric="logloss"),
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.05, 0.1, 0.2]
            }
        ),
        "LightGBM": (
            lgb.LGBMClassifier(random_state=42, verbose=-1),
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 7, -1],
                "learning_rate": [0.01, 0.05, 0.1, 0.2]
            }
        ),
        "CatBoost": (
            CatBoostClassifier(random_state=42, verbose=0),
            {
                "iterations": [50, 100, 150],
                "depth": [4, 6, 8],
                "learning_rate": [0.01, 0.05, 0.1]
            }
        )
    }
    return grids

def train_and_evaluate_all():
    # Set MLflow experiment name
    mlflow.set_experiment("Patient_Readmission_Prediction")
    
    # Check data
    data_path = os.path.join("data", "raw", "patients.csv")
    if not os.path.exists(data_path):
        print("Raw data not found. Running synthetic data generator first...")
        df = generate_synthetic_data(1200)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
    
    # Feature engineering
    print("Applying feature engineering...")
    df_feat = add_derived_features(df)
    
    # Save processed data
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    df_feat.to_csv(os.path.join(processed_dir, "processed_patients.csv"), index=False)
    
    # Split
    X = df_feat.drop(columns=["patient_id", "name", "readmitted"])
    y = df_feat["readmitted"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Preprocessor fit and transform
    print("Fitting and transforming preprocessing pipeline...")
    preprocessor = build_preprocessing_pipeline()
    
    # Fit preprocessor
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get column names after transformation for feature tracking
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_COLS))
    processed_columns = NUMERICAL_COLS + cat_feature_names + BINARY_COLS
    
    # Save pipeline
    pipeline_path = os.path.join("models", "preprocessor.joblib")
    save_pipeline(preprocessor, pipeline_path)
    
    # Dictionary to save best performance parameters
    best_recall = 0
    best_model_name = ""
    best_model_obj = None
    best_metrics = {}
    
    grids = get_tuning_grids()
    
    for model_name, (model, grid) in grids.items():
        print(f"\n--- Tuning and Training: {model_name} ---")
        
        with mlflow.start_run(run_name=model_name):
            # Hyperparameter Search (focused on Recall)
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=grid,
                n_iter=5,
                scoring="recall",
                cv=3,
                random_state=42,
                n_jobs=-1
            )
            
            search.fit(X_train_processed, y_train)
            best_tuned_model = search.best_estimator_
            
            # Predict
            y_pred = best_tuned_model.predict(X_test_processed)
            y_prob = best_tuned_model.predict_proba(X_test_processed)[:, 1]
            
            # Compute metrics
            acc = accuracy_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            
            print(f"Results for {model_name}:")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  Recall (Target Metric): {rec:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  ROC-AUC: {auc:.4f}")
            
            # Log params & metrics
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("recall", rec)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("roc_auc", auc)
            
            # Log Model to MLflow
            if model_name == "XGBoost":
                mlflow.xgboost.log_model(best_tuned_model, "model")
            elif model_name == "LightGBM":
                mlflow.lightgbm.log_model(best_tuned_model, "model")
            else:
                mlflow.sklearn.log_model(best_tuned_model, "model")
            
            # Save if it's the best model (Healthcare Focus: MAXIMIZE RECALL)
            # If recall is same, tie-break with F1
            if rec > best_recall or (rec == best_recall and f1 > best_metrics.get("f1_score", 0)):
                best_recall = rec
                best_model_name = model_name
                best_model_obj = best_tuned_model
                best_metrics = {
                    "accuracy": acc,
                    "recall": rec,
                    "f1_score": f1,
                    "roc_auc": auc
                }
    
    print(f"\n==================================================")
    print(f"BEST MODEL SELECTED: {best_model_name}")
    print(f"Recall: {best_metrics['recall']:.4f}")
    print(f"F1-Score: {best_metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {best_metrics['roc_auc']:.4f}")
    print(f"==================================================")
    
    # Save the absolute best model
    model_save_path = os.path.join("models", "best_model.joblib")
    joblib.dump(best_model_obj, model_save_path)
    
    # Save feature names list for feature importance / SHAP matching
    feature_meta = {
        "features": processed_columns,
        "model_name": best_model_name,
        "metrics": best_metrics
    }
    joblib.dump(feature_meta, os.path.join("models", "feature_metadata.joblib"))
    print(f"Saved best model object to {model_save_path}")
    
    # Log best metadata as artifact in parent MLflow run
    with open("models/metrics.json", "w") as f:
        import json
        json.dump(best_metrics, f)
        
    return best_model_name, best_metrics

if __name__ == "__main__":
    train_and_evaluate_all()
