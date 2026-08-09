import os
import sys
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logger


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join(
        "artifacts",
        "preprocessor.pkl"
    )


class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """
        Creates preprocessing pipelines for numerical and categorical features.
        """

        try:

            numerical_columns = [
                "Age",
                "Years of Experience"
            ]

            categorical_columns = [
                "Gender",
                "Education Level",
                "Job Title"
            ]

            logger.info("Creating Numerical Pipeline")

            numerical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            logger.info("Creating Categorical Pipeline")

            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehotencoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False))
                ]
            )

            logger.info("Combining Numerical and Categorical Pipelines")

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", numerical_pipeline, numerical_columns),
                    ("cat_pipeline", categorical_pipeline, categorical_columns)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):

        try:

            logger.info("Loading train and test datasets")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            preprocessing_obj = self.get_data_transformer_object()

            target_column = "Salary"

            input_feature_train_df = train_df.drop(columns=[target_column], axis=1)
            target_feature_train_df = train_df[target_column]

            input_feature_test_df = test_df.drop(columns=[target_column], axis=1)
            target_feature_test_df = test_df[target_column]

            logger.info("Applying preprocessing object on training data")

            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )

            logger.info("Applying preprocessing object on testing data")

            input_feature_test_arr = preprocessing_obj.transform(
                input_feature_test_df
            )

            # Convert sparse matrices to dense arrays if required
            if hasattr(input_feature_train_arr, "toarray"):
                input_feature_train_arr = input_feature_train_arr.toarray()

            if hasattr(input_feature_test_arr, "toarray"):
                input_feature_test_arr = input_feature_test_arr.toarray()

            # Convert target to column vectors
            target_feature_train_arr = target_feature_train_df.to_numpy().reshape(-1, 1)
            target_feature_test_arr = target_feature_test_df.to_numpy().reshape(-1, 1)

            # Debugging prints (remove later if you want)
            print("Train Features Shape :", input_feature_train_arr.shape)
            print("Train Target Shape   :", target_feature_train_arr.shape)

            print("Test Features Shape  :", input_feature_test_arr.shape)
            print("Test Target Shape    :", target_feature_test_arr.shape)

            # Merge features and target
            train_arr = np.hstack(
                (input_feature_train_arr, target_feature_train_arr)
            )

            test_arr = np.hstack(
                (input_feature_test_arr, target_feature_test_arr)
            )

            logger.info("Saving preprocessing object")

            joblib.dump(
                preprocessing_obj,
                self.data_transformation_config.preprocessor_obj_file_path
            )

            logger.info("Data Transformation Completed Successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)