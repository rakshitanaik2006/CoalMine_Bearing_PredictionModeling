from flaml import AutoML
from pathlib import Path
from src.logger import logger

# Define path_lib
path_lib = Path(__file__).parent.parent

# Define path_root
path_root = path_lib/"logs"

def model_build(X_train_resample, y_train_resample):
    try:
        automl = AutoML()
        
        automl_settings = {
            "time_budget": 60,  # In seconds
            "metric": 'accuracy', #Primary metric for hyperparameter optimization
            "task": 'classification',  # Task type
            "log_file_name": path_root/'flaml.log',  # Log file name
        }
        
        automl.fit(X_train_resample, y_train_resample, 
                   **automl_settings) # Seen Data
        return automl
    except Exception as e:
        logger.exception(f'Error occurred in model_build: {e}')
        raise