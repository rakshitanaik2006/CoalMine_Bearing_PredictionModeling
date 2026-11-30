import pandas as pd
from sklearn import pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer,KNNImputer
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from src.logger import logger


def data_preprocessing(df):

    try :
        logger.info(f'The Data Preprocessing Started......')

        # Step 1 : Drop the duplicates values
        df.drop_duplicates(inplace = True)
        
        logger.info(f'After dropping duplicated values: {df.shape}')

        #step 2 : Feture Enginerring(Optional)**

        #Step 3 : Split the dataset into X and y 

        X = df.drop(columns = ['record_id', 'timestamp',
                                'mine_id', 'conveyor_id',
                                 'idler_id','failure_within_7_days'])

        y = df['failure_within_7_days']
        
        logger.info(f'Independent Columns(X) : {X.columns}')
        logger.info(f'Target Column(y) : {y.name}')

        #Step 4 : Split the dataset into train and test
        X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                        test_size= 0.3,
                                                        random_state=1)
        
        logger.info(f'Train Data Shape: {X_train.shape} | Test Data Shape: {X_test.shape}')

        #step 5 : Segregate numerical and categorical column
        
        numerical_col = X_train.select_dtypes(exclude='object').columns
        categorical_col = X_train.select_dtypes(include='object').columns

        #step 6: Create numerical pipeline 

        numerical_pipeline = Pipeline([('Imputation',KNNImputer()),  #It works on 
                                       ('Scaling',MinMaxScaler())])
        
        # step 7: categorical pipeline 

        categorical_pipeline = Pipeline([("imputation",SimpleImputer(strategy = "most_frequent")),
                                         ("encoder",OneHotEncoder(handle_unknown = "ignore"))])


        # step 8: Use columnTransformer to concat numerical and categorical Pipeline

        transformer = ColumnTransformer([("numerical_pipeline",numerical_pipeline,numerical_col),
                                         
                                         ('categorical_pipeline',categorical_pipeline,categorical_col)])
        
        # step 9: Use transformer to transform the train and test data
        X_train_transform = transformer.fit_transform(X_train)  # Seen Data 
        X_test_transform = transformer.transform(X_test)        # Unseen Data
        
        logger.info(f'Transform Train Data Shape: {X_train_transform.shape} | Transform Test Data Shape: {X_test_transform.shape}')
        
        # step 10: Use SMOTE Technique to balance target column
        sm = SMOTE(random_state=1)
        X_train_resample,y_train_resample = sm.fit_resample(X_train_transform,y_train)
        
        logger.info(f'Before Resample y_train: {y_train.shape} | After Resample y_train: {y_train_resample.shape}')

        
        # step 11: Return the data values
        logger.info(f'The Data Preprocessing Completed Successfully .....')
        return X_train_resample,X_test_transform,y_train_resample,y_test
    
    

    except Exception as e : 
        logger.exception(f'Exception occurs {e}')

    raise
    
    
    
