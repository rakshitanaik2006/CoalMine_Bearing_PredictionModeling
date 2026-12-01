from src.logger import logger


def  model_prediction(automl, X_test_transform):
    try:
        logger.info('Starting model prediction...') 
        y_pred = automl.predict(X_test_transform) # Unseen Data
        
        logger.info('Model prediction completed successfully.')
        
        return y_pred
    except Exception as e:
        logger.exception(f'Error occurred in model_prediction: {e}')
    raise