import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

# Adjust path to import local modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from utils import read_yaml

def generate_synthetic_diabetes_data(num_records: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generates a clinically realistic synthetic Pima Indians Diabetes Dataset."""
    np.random.seed(seed)
    
    pregnancies = np.random.randint(0, 13, size=num_records)
    glucose = np.random.normal(120, 30, size=num_records).clip(50, 200).astype(int)
    blood_pressure = np.random.normal(72, 12, size=num_records).clip(40, 122).astype(int)
    skin_thickness = np.random.normal(20, 10, size=num_records).clip(0, 80).astype(int)
    insulin = np.random.normal(80, 70, size=num_records).clip(0, 600).astype(int)
    bmi = np.random.normal(32, 6, size=num_records).clip(15, 60).round(1)
    dpf = np.random.exponential(0.4, size=num_records).clip(0.08, 2.4).round(3)
    age = np.random.normal(33, 11, size=num_records).clip(21, 81).astype(int)
    
    # Simulate binary target outcome based on diagnostic guidelines
    # High glucose, high BMI, and age increase diabetes risk probability
    z = -4.5
    z += 0.03 * (glucose - 100)
    z += 0.08 * (bmi - 25)
    z += 0.02 * (age - 30)
    z += 0.15 * pregnancies
    z += 0.30 * dpf
    
    prob = 1 / (1 + np.exp(-z))
    outcome = np.random.binomial(1, prob)
    
    df = pd.DataFrame({
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
        "Outcome": outcome
    })
    return df

@dataclass
class DataIngestionConfig:
    def __init__(self):
        params = read_yaml("params.yaml")["data_ingestion"]
        self.raw_data_path: str = params["raw_data_path"]
        self.train_data_path: str = params["train_data_path"]
        self.test_data_path: str = params["test_data_path"]
        self.test_size: float = params["test_size"]

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logger.info("Entered data ingestion method or component")
        try:
            # Source file path
            source_data_dir = os.path.join("data")
            os.makedirs(source_data_dir, exist_ok=True)
            source_data_path = os.path.join(source_data_dir, "diabetes.csv")
            
            if not os.path.exists(source_data_path):
                logger.info("Pima Indians source csv not found. Generating synthetic dataset...")
                df_source = generate_synthetic_diabetes_data(800)
                df_source.to_csv(source_data_path, index=False)
                logger.info(f"Generated and saved synthetic csv to {source_data_path}")
            else:
                df_source = pd.read_csv(source_data_path)
                
            # Create target artifacts folder
            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df_source.to_csv(self.ingestion_config.raw_data_path, index=False)
            
            logger.info("Train test split initiated")
            train_set, test_set = train_test_split(
                df_source, 
                test_size=self.ingestion_config.test_size, 
                random_state=42, 
                stratify=df_source["Outcome"]
            )
            
            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)
            
            logger.info("Ingestion of the data is completed")
            
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
            
        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    obj = DataIngestion()
    obj.initiate_data_ingestion()
