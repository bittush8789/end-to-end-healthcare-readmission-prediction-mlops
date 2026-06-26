import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from utils import load_object, read_yaml

class PredictionPipeline:
    def __init__(self):
        # Retrieve object paths from configurations
        params_yaml = read_yaml("params.yaml")
        self.preprocessor_path = params_yaml["data_transformation"]["preprocessor_obj_file_path"]
        self.model_path = params_yaml["model_trainer"]["model_obj_file_path"]

    def predict(self, features: pd.DataFrame) -> tuple:
        """Transforms input features and runs predictions using the loaded model."""
        try:
            logger.info("Loading preprocessor and model for prediction")
            preprocessor = load_object(file_path=self.preprocessor_path)
            model = load_object(file_path=self.model_path)

            logger.info("Scaling features and predicting")
            scaled_features = preprocessor.transform(features)
            
            preds = model.predict(scaled_features)
            probs = model.predict_proba(scaled_features)[:, 1] if hasattr(model, "predict_proba") else preds
            
            return preds, probs
            
        except Exception as e:
            raise CustomException(e, sys)

class CustomData:
    def __init__(
        self,
        pregnancies: int,
        glucose: float,
        blood_pressure: float,
        skin_thickness: float,
        insulin: float,
        bmi: float,
        diabetes_pedigree_function: float,
        age: int
    ):
        self.pregnancies = pregnancies
        self.glucose = glucose
        self.blood_pressure = blood_pressure
        self.skin_thickness = skin_thickness
        self.insulin = insulin
        self.bmi = bmi
        self.diabetes_pedigree_function = diabetes_pedigree_function
        self.age = age

    def get_data_as_data_frame(self) -> pd.DataFrame:
        """Transforms custom input features into a Pandas DataFrame."""
        try:
            custom_data_input_dict = {
                "Pregnancies": [self.pregnancies],
                "Glucose": [self.glucose],
                "BloodPressure": [self.blood_pressure],
                "SkinThickness": [self.skin_thickness],
                "Insulin": [self.insulin],
                "BMI": [self.bmi],
                "DiabetesPedigreeFunction": [self.diabetes_pedigree_function],
                "Age": [self.age],
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise CustomException(e, sys)
