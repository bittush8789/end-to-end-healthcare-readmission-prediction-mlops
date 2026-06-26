import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from components.data_ingestion import DataIngestion

def main():
    print("Generating dataset...")
    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()
    print("Dataset generation complete.")

if __name__ == "__main__":
    main()
