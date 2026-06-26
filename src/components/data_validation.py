import os
import sys
import pandas as pd
from dataclasses import dataclass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exception import CustomException
from logger import logger
from utils import write_yaml

@dataclass
class DataValidationConfig:
    validation_report_path: str = os.path.join("artifacts", "validation_report.yaml")
    expected_columns: list = None

    def __post_init__(self):
        self.expected_columns = [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
            "Outcome"
        ]

class DataValidation:
    def __init__(self):
        self.validation_config = DataValidationConfig()

    def validate_dataset(self, file_path: str) -> bool:
        """Validates the schema, columns, nulls and types of the dataset."""
        logger.info(f"Starting data validation for {file_path}")
        try:
            df = pd.read_csv(file_path)
            validation_status = True
            errors = []

            # 1. Check if file is empty
            if df.empty:
                validation_status = False
                errors.append("Dataset is empty.")

            # 2. Check all expected columns exist
            for col in self.validation_config.expected_columns:
                if col not in df.columns:
                    validation_status = False
                    errors.append(f"Column '{col}' is missing.")

            # 3. Check for high proportion of missing values (null values)
            null_counts = df.isnull().sum().to_dict()
            for col, null_count in null_counts.items():
                if null_count > 0:
                    errors.append(f"Column '{col}' has {null_count} null value(s).")
                    # We might still consider it valid depending on threshold, but let's report it

            # 4. Validate numerical types
            for col in df.columns:
                if col in self.validation_config.expected_columns:
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        validation_status = False
                        errors.append(f"Column '{col}' is not numeric. Type: {df[col].dtype}")

            report = {
                "validation_status": validation_status,
                "errors": errors,
                "null_counts": {str(k): int(v) for k, v in null_counts.items()},
                "number_of_columns": len(df.columns),
                "number_of_rows": len(df),
                "file_path": file_path
            }

            write_yaml(self.validation_config.validation_report_path, report)
            logger.info(f"Data validation report written to {self.validation_config.validation_report_path}")
            return validation_status

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    validator = DataValidation()
    status = validator.validate_dataset(os.path.join("artifacts", "raw.csv"))
    print(f"Validation status: {status}")
