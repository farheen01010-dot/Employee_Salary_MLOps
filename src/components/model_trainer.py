
import os
import sys
from dataclasses import dataclass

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

from src.utils import (
    save_object,
    evaluate_models,
    save_evaluation_report
)


@dataclass
class ModelTrainerConfig:

    trained_model_file_path = os.path.join(
        "artifacts",
        "model.pkl"
    )

    evaluation_report_file_path = os.path.join(
        "artifacts",
        "model_evaluation_report.csv"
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

            logger.info("Starting model evaluation")

            # Evaluate all models
            model_report = evaluate_models(
                X_train,
                y_train,
                X_test,
                y_test,
                models
            )

            # Display evaluation results
            print("\n========== Model Evaluation Report ==========")

            for name, metrics in model_report.items():

                print(f"\n{name}")

                print(f"MAE      : {metrics['MAE']:.2f}")

                print(f"RMSE     : {metrics['RMSE']:.2f}")

                print(f"R2 Score : {metrics['R2 Score']:.4f}")

            print("\n=============================================\n")

            # Select the model with the highest R2 score
            best_model_name = max(
                model_report,
                key=lambda name: model_report[name]["R2 Score"]
            )

            best_model = models[best_model_name]

            best_model_score = model_report[best_model_name]["R2 Score"]

            logger.info(f"Best Model: {best_model_name}")

            logger.info(f"Best R2 Score: {best_model_score}")

            # Save the best model
            save_object(
                self.model_trainer_config.trained_model_file_path,
                best_model
            )

            # Save evaluation report
            evaluation_df = save_evaluation_report(
                model_report,
                self.model_trainer_config.evaluation_report_file_path
            )

            print("\nSaved evaluation report:")
            print(self.model_trainer_config.evaluation_report_file_path)

            print("\nBest Model:", best_model_name)
            print(f"Best R2 Score: {best_model_score:.4f}")

            logger.info("Model evaluation report saved successfully")

            return best_model_score

        except Exception as e:

            raise CustomException(e, sys)
