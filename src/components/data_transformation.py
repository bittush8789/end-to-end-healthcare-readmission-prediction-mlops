import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from utils import save_object, read_yaml

@dataclass
class DataTransformationConfig:
    def __init__(self):
        params = read_yaml("params.yaml")["data_transformation"]
        self.preprocessor_obj_file_path: str = params["preprocessor_obj_file_path"]

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """Creates and returns the data transformation/preprocessing pipeline (StandardScaler for Pima Indian features)."""
        try:
            # We scale all input columns (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)
            scaler = StandardScaler()
            return scaler
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path: str, test_path: str):
        """Applies transformation and returns train/test numpy arrays along with saving preprocessor."""
        logger.info("Initiated data transformation component")
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logger.info("Loaded train and test datasets. Columns: " + str(list(train_df.columns)))

            target_column_name = "Outcome"
            
            # Separate input features and target features
            input_feature_train_df = train_df.drop(columns=[target_column_name], axis=1)
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name], axis=1)
            target_feature_test_df = test_df[target_column_name]

            logger.info("Obtaining preprocessor object")
            preprocessing_obj = self.get_data_transformer_object()

            logger.info("Fitting and transforming train and test datasets")
            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            # Concatenate input arrays and target arrays
            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logger.info(f"Saving preprocessor object to: {self.data_transformation_config.preprocessor_obj_file_path}")
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    dt = DataTransformation()
    train_arr, test_arr, preprocessor_path = dt.initiate_data_transformation(
        os.path.join("artifacts", "train.csv"),
        os.path.join("artifacts", "test.csv")
    )
    print(f"Preprocessor saved at: {preprocessor_path}")
