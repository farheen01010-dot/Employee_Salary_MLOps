import os
import sys

import pandas as pd

from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    """
    Loads the trained model and preprocessor,
    transforms new data, and returns predictions.
    """

    def __init__(self):

        self.model_path = os.path.join(
            "artifacts",
            "model.pkl"
        )

        self.preprocessor_path = os.path.join(
            "artifacts",
            "preprocessor.pkl"
        )

    def predict(self, features):

        try:

            model = load_object(self.model_path)

            preprocessor = load_object(self.preprocessor_path)

            scaled_data = preprocessor.transform(features)

            prediction = model.predict(scaled_data)

            return prediction

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    """
    Converts user input into a DataFrame
    suitable for the prediction pipeline.
    """

    def __init__(
        self,
        Age,
        Gender,
        Education_Level,
        Job_Title,
        Years_of_Experience
    ):

        self.Age = Age
        self.Gender = Gender
        self.Education_Level = Education_Level
        self.Job_Title = Job_Title
        self.Years_of_Experience = Years_of_Experience

    def get_data_as_dataframe(self):

        try:

            custom_data_input_dict = {

                "Age": [self.Age],

                "Gender": [self.Gender],

                "Education Level": [self.Education_Level],

                "Job Title": [self.Job_Title],

                "Years of Experience": [self.Years_of_Experience]

            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)