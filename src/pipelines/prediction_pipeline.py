import pandas as pd
import os, sys
import numpy as np

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object


class PredictionPipeline:
    def __init__(self):
        pass

    def predicted(self, features):
        try:
            preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')
            model_path = os.path.join('artifacts', 'model.pkl')

            preprocessor = load_object(preprocessor_path)
            model = load_object(model_path)

            data_scale = preprocessor.transform(features)
            pred = model.predict(data_scale)

            if pred[0] == 0:
                return 'Churn'
            else:
                return 'Not Churn'

        except Exception as e:
            logging.info(f'Error in Model Prediction {e}')
            raise CustomException(e, sys)


class CustomData:
    def __init__(self,
                 names: str,
                 age: float,
                 total_purchase: float,
                 account_manager: float,
                 years: float,
                 num_sites: float,
                 location: str,
                 company: str,
                 days: float,
                 tenure_years: float):

        self.names = names
        self.age = age
        self.total_purchase = total_purchase
        self.account_manager = account_manager
        self.years = years
        self.num_sites = num_sites
        self.location = location
        self.company = company
        self.days = days
        self.tenure_years = tenure_years

    def get_dataframe(self):
        """
        Convert the input data into a pandas DataFrame
        so that pipeline can process it
        """
        try:
            data_dict = {
                "names": [self.names],
                "age": [self.age],
                "total_purchase": [self.total_purchase],
                "account_manager": [self.account_manager],
                "years": [self.years],
                "num_sites": [self.num_sites],
                "location": [self.location],
                "company": [self.company],
                "days": [self.days],
                "tenure_years": [self.tenure_years]
            }

            df = pd.DataFrame(data_dict)
            logging.info("Custom data converted to DataFrame successfully")
            return df

        except Exception as e:
            logging.info(f'Error in dataframe creation {e}')
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Step 1: Create CustomData object
    custom_input = CustomData(
        names="Paul Wagner",
        age=42,
        total_purchase=10427.12,
        account_manager=1,
        years=6.64,
        num_sites=10,
        location="49936 Colleen Stream Port Elizabeth, MN 80287-538549936 Colleen Stream Port Elizabeth, MN 80287-538549936 Colleen Stream Port Elizabeth, MN 80287-5385",
        company="Santos, Jackson",
        days=5230,  # recently contacted
        tenure_years=14.32876712
    )

    # Step 2: Convert to DataFrame
    df = custom_input.get_dataframe()

    # Step 3: Run prediction
    pipeline = PredictionPipeline()
    result = pipeline.predicted(df)
    print("Final Prediction:", result)
