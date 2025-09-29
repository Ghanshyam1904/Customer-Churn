import pandas
import numpy
import os
import sys

import pandas as pd

from src.exception import CustomException
from src.logger import logging
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

@dataclass
class DataIngestionConfig:
    train_data_path = os.path.join('artifacts','train.csv')
    test_data_path = os.path.join('artifacts','test.csv')
    raw_data_path = os.path.join('artifacts','raw.csv')

class DataIngestion:
    def __init__(self):
        self.data_ingestion = DataIngestionConfig()

    def initiate_data_ingestion(self):
        try:
            logging.info('Data Ingestion Working Started')

            # Reading the Dataset
            df = pd.read_csv(os.path.join('notebook/Dataset/','churn.csv'))

            # Store the raw dataset into artifacts
            os.makedirs(os.path.dirname(self.data_ingestion.raw_data_path),exist_ok=True)
            df.to_csv(self.data_ingestion.raw_data_path,header=True,index=False)

            logging.info('Training and Testing')
            train_set,test_set = train_test_split(df,test_size=0.3,random_state=42)

            # Store train and test set into artifacts
            train_set.to_csv(self.data_ingestion.train_data_path,header=True,index=False)
            test_set.to_csv(self.data_ingestion.test_data_path,header=True,index=False)

            return (
                self.data_ingestion.train_data_path,
                self.data_ingestion.test_data_path
            )


        except Exception as e:
            logging.info(f'Error in Data Ingestion {e}')
            CustomException(e,sys)