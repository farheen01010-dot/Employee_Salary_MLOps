import os
import sys
from dataclasses import dataclass

import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from src.exception import CustomException
from src.logger import logger
from src.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join(
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):

        try:

            logger.info("Splitting training and testing arrays")

            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            models = {

                "Linear Regression": LinearRegression(),

                "Decision Tree": DecisionTreeRegressor(
                    random_state=42
                ),

                "Random Forest": RandomForestRegressor(
                    random_state=42
                ),

                "Gradient Boosting": GradientBoostingRegressor(
                    random_state=42
                ),

                "XGBoost": XGBRegressor(
                    random_state=42,
                    objective="reg:squarederror"
                ),

                "CatBoost": CatBoostRegressor(
                    verbose=False,
                    random_state=42
                )

            }

            logger.info("Evaluating models")

            model_report = evaluate_models(
                X_train,
                y_train,
                X_test,
                y_test,
                models
            )

            print("\n========== Model Scores ==========")

            for name, score in model_report.items():
                print(f"{name:20s} : {score:.4f}")

            print("==================================\n")

            best_model_score = max(model_report.values())

            best_model_name = max(
                model_report,
                key=model_report.get
            )

            best_model = models[best_model_name]

            logger.info(
                f"Best Model : {best_model_name}"
            )

            logger.info(
                f"Best Score : {best_model_score}"
            )

            save_object(
                self.model_trainer_config.trained_model_file_path,
                best_model
            )

            print(f"Best Model : {best_model_name}")
            print(f"Best Score : {best_model_score:.4f}")

            return best_model_score

        except Exception as e:
            raise CustomException(e, sys)