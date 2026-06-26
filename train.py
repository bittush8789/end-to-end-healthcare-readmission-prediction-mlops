import os
import sys

# Add src to python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from pipeline.training_pipeline import TrainingPipeline
from logger import logger

def main():
    try:
        logger.info("Starting training execution from train.py root script")
        pipeline = TrainingPipeline()
        metrics = pipeline.run_pipeline()
        print(f"Training completed successfully. Metrics: {metrics}")
    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
