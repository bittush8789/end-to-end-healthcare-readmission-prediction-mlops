import os
import sys
import pickle
import yaml
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from exception import CustomException
from logger import logger

def save_object(file_path: str, obj):
    """Saves a python object using pickle serialization."""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logger.info(f"Saved object to {file_path}")
    except Exception as e:
        raise CustomException(e, sys)

def load_object(file_path: str):
    """Loads a serialized python object from a file."""
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)

def read_yaml(file_path: str) -> dict:
    """Reads a YAML file and returns a dictionary."""
    try:
        with open(file_path, "r") as file:
            return yaml.safe_load(file)
    except Exception as e:
        raise CustomException(e, sys)

def write_yaml(file_path: str, data: dict):
    """Writes a dictionary to a YAML file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w") as file:
            yaml.safe_dump(data, file)
    except Exception as e:
        raise CustomException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, models: dict, params: dict) -> dict:
    """
    Trains multiple models using GridSearchCV and evaluates performance.
    """
    try:
        report = {}
        for i in range(len(list(models))):
            model_name = list(models.keys())[i]
            model = list(models.values())[i]
            para = params[model_name]
            
            logger.info(f"Tuning and training model: {model_name}")
            gs = GridSearchCV(model, para, cv=3, n_jobs=-1, scoring="accuracy")
            gs.fit(X_train, y_train)
            
            model.set_params(**gs.best_params_)
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
            
            # Scoring metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            
            report[model_name] = {
                "model_object": model,
                "best_params": gs.best_params_,
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1_score": float(f1),
                "roc_auc": float(auc)
            }
            
            logger.info(f"Model {model_name} best params: {gs.best_params_} | Accuracy: {acc:.4f}")
            
        return report
    except Exception as e:
        raise CustomException(e, sys)
