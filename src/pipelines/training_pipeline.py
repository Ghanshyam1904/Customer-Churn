from src.logger import logging

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

if __name__ == '__main__':
    ingestion = DataIngestion()
    train_arr,test_arr = ingestion.initiate_data_ingestion()
    print(f'{train_arr,test_arr}')
    logging.info(f'Training and Testing Array {train_arr,test_arr}')

    transform = DataTransformation()
    train_arr,test_arr,_ = transform.initiate_data_transformation(train_arr,test_arr)
    print(f'Training and Testing {train_arr,test_arr}')
    logging.info(f'Training and Testing {train_arr,test_arr}')

    trainer = ModelTrainer()
    trainer.initiate_model_training(train_arr,test_arr)