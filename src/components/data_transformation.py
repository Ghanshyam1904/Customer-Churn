import os,sys

import pandas as pd
import numpy as np

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from dataclasses import dataclass

# Feature Engineering
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


@dataclass
class DataTransformationConfig:
    preprocessor_obj = os.path.join('artifacts','preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformation(self):
        try:
            logging.info('Data Transformation Working is started')
            # Separate categorical and numerical cols
            num_cols = ['age', 'total_purchase', 'account_manager', 'years', 'num_sites', 'days', 'tenure_years']
            cat_cols = ['names', 'location', 'company']

            logging.info('Pipeline is initiated')
            # Working on pipeline
            num_trans = Pipeline(steps=[
                ('scaler', StandardScaler())
            ])

            cat_trans = Pipeline(steps=[
                ('encoder', OneHotEncoder(handle_unknown='ignore',sparse_output=False))
            ])
            # Create Preprocessor
            preprocessor = ColumnTransformer(transformers=[
                ('num', num_trans, num_cols),
                ('cat', cat_trans, cat_cols)
            ])
            logging.info('pipeline is completed')
            return preprocessor
        except Exception as e:
            logging.info(f'Error in Getting Transformation')
            CustomException(e,sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info('Read train and test data completed')
            logging.info(f'Train DataFrame Head : \n{train_df.head().to_string()}')
            logging.info(f'Test DataFrame Head : \n{test_df.head().to_string()}')
            logging.info('Obtaining preprocessing object')

            preprocessor_obj = self.get_data_transformation()

            target_col = 'churn'

            # Feature into Dependant and In-Dependant Feature
            input_feature_train_df = train_df.drop(columns=[target_col], axis=1)
            target_feature_train_df = train_df[target_col]

            input_feature_test_df = test_df.drop(columns=[target_col], axis=1)
            target_feature_test_df = test_df[target_col]

            # Apply the transformation
            input_feature_train_arr = preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_obj.transform(input_feature_test_df)

            logging.info('Applying the preprocessing training and testing data')

            # ✅ Only combine transformed features + target (not raw DataFrame)
            train_arr = np.c_[input_feature_train_arr, target_feature_train_df.values]
            test_arr = np.c_[input_feature_test_arr, target_feature_test_df.values]

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj,
                obj=preprocessor_obj
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj
            )
        except Exception as e:
            logging.info(f'Error in Data Transformation {e}')
            raise CustomException(e, sys)

