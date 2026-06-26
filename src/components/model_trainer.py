import os
import sys
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from utils import save_object, read_yaml, evaluate_models

@dataclass
class ModelTrainerConfig:
    def __init__(self):
        params = read_yaml("params.yaml")["model_trainer"]
        self.trained_model_file_path: str = params["model_obj_file_path"]

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        """Trains multiple models, evaluates them, and saves the best model."""
        logger.info("Initiating model training component")
        try:
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "LogisticRegression": LogisticRegression(random_state=42),
                "RandomForest": RandomForestClassifier(random_state=42),
                "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric="logloss")
            }

            # Read parameters from params.yaml
            all_params = read_yaml("params.yaml")["params"]

            # Evaluate models using utils.evaluate_models
            model_report: dict = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=all_params
            )

            # Find the best model based on accuracy
            best_model_score = -1
            best_model_name = None
            best_model_details = None

            for model_name, details in model_report.items():
                if details["accuracy"] > best_model_score:
                    best_model_score = details["accuracy"]
                    best_model_name = model_name
                    best_model_details = details

            if best_model_score < 0.6:
                raise CustomException("No model performed with accuracy greater than 60%", sys)

            logger.info(f"Best model found: {best_model_name} with accuracy: {best_model_score:.4f}")

            best_model = best_model_details["model_object"]

            # Ensure model path directory exists
            os.makedirs(os.path.dirname(self.model_trainer_config.trained_model_file_path), exist_ok=True)

            logger.info(f"Saving best model to {self.model_trainer_config.trained_model_file_path}")
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            # Return the best model name, report details, and path
            return best_model_name, best_model_details, self.model_trainer_config.trained_model_file_path

        except Exception as e:
            raise CustomException(e, sys)
