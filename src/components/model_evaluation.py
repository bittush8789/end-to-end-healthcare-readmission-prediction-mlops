import os
import sys
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from utils import load_object

class ModelEvaluation:
    def __init__(self):
        self.metrics_file_path = os.path.join("artifacts", "metrics.json")

    def evaluate_model(self, model_path: str, test_array) -> dict:
        """Evaluates the saved model using the test array and saves evaluation metrics."""
        logger.info(f"Initiated model evaluation for {model_path}")
        try:
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            logger.info(f"Loading model from {model_path}")
            model = load_object(model_path)

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)

            metrics = {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1_score": float(f1),
                "roc_auc": float(auc)
            }

            logger.info(f"Evaluation metrics: {metrics}")
            
            os.makedirs(os.path.dirname(self.metrics_file_path), exist_ok=True)
            with open(self.metrics_file_path, "w") as f:
                json.dump(metrics, f, indent=4)
            logger.info(f"Evaluation metrics saved to {self.metrics_file_path}")

            return metrics

        except Exception as e:
            raise CustomException(e, sys)
