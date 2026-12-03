from flaml import AutoML
from pathlib import Path
from src.logger import logger
import pickle


#Define path_lib 
path_lib = Path(__file__).parent.parent

#Define Path for logs and models
path_logs =  path_lib / 'logs'
path_models = path_lib / 'models'

#If folder does not exist then create them 
path_logs.mkdir(parents=True, exist_ok=True)
path_models.mkdir(parents=True, exist_ok=True)

def model_build(X_train_resample,y_train_resample):
    try:
        #Define automation model using flaml Library
        automl = AutoML()
        
        automl_settings = {
            "time_budget": 60,  # total running time in seconds
            "metric": 'accuracy',  # primary metrics for hyperparameter optimization
            "task": 'classification',  # task type
            "log_file_name": path_logs / 'flaml.log',  # flaml log file
        }
        
        automl.fit(X_train_resample, y_train_resample, 
                   **automl_settings)
        
        #Saving pickle file of the model
        model_path = path_models / 'automl_model.pkl'
        
        #Process of serializing the model using pickle
        with open(model_path, 'wb') as f:
            pickle.dump(automl, f)
            
        return automl
    
    except Exception as e:
        logger.exception(f'Exception Occurs in model_build: {e}')
    raise
