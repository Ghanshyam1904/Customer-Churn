import numpy as np
import pandas as pd
import os
import sys

# models
from sklearn.ensemble import AdaBoostClassifier

# packages
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.utils import evaluate_model
from sklearn.metrics import accuracy_score
from dataclasses import dataclass


@dataclass
class ModelTrainierConfiguration:
    trainied_model_file_path = os.path.join('artifacts', 'model.pkl')


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainierConfiguration()

    def initiate_model_training(self, train_array, test_array):
        try:
            logging.info('Splitting data into dependant and in-dependant features variable from the train and test set')
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            logging.info('X_train and Y_train are splitting into dependant and in-dependant')

            models = {
                'Adaboost': AdaBoostClassifier()
            }

            model_report: dict = evaluate_model(X_train, y_train, X_test, y_test, models)
            print(model_report)
            print('\n =======================================================')
            logging.info(f"Model Report {model_report}")

            # Getting the best model from the dictionary
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

            # ✅ Training vs Testing Accuracy for Overfitting Check
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_test_pred)

            print(f"Training Accuracy: {train_acc}")
            print(f"Testing Accuracy : {test_acc}")

            if train_acc - test_acc > 0.1:
                print("⚠️ Model is Overfitting!")
            else:
                print("✅ Model is Generalizing well.")

            print('\n =========================================================================================')
            logging.info(f'Best Model Found , Model Name is = {best_model_name}, Accuracy Score is {best_model_score}')
            print(f'Best Model Found , Model Name is = {best_model_name}, Accuracy Score is {best_model_score}')

            save_object(
                file_path=self.model_trainer_config.trainied_model_file_path,
                obj=best_model
            )
        except Exception as e:
            logging.info(f'Error in model training {e}')
            CustomException(e, sys)
