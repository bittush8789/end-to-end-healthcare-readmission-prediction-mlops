import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from components.data_ingestion import DataIngestion
from components.data_validation import DataValidation
from components.data_transformation import DataTransformation
from components.model_trainer import ModelTrainer
from components.model_evaluation import ModelEvaluation

class TrainingPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        """Runs the entire end-to-end ML training pipeline."""
        try:
            logger.info("====== Starting Training Pipeline ======")
            
            # 1. Ingestion
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()
            
            # 2. Validation
            validation = DataValidation()
            validation_status = validation.validate_dataset(train_path)
            if not validation_status:
                logger.warning("Dataset failed validation checks! Proceeding with caution.")
            
            # 3. Transformation
            transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = transformation.initiate_data_transformation(train_path, test_path)
            
            # 4. Model Training
            trainer = ModelTrainer()
            best_model_name, best_model_details, model_path = trainer.initiate_model_trainer(train_arr, test_arr)
            
            # 5. Model Evaluation
            evaluation = ModelEvaluation()
            metrics = evaluation.evaluate_model(model_path, test_arr)
            
            logger.info("====== Training Pipeline Completed Successfully ======")
            return metrics

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()
