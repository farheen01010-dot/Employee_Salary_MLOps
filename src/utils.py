
import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from src.exception import CustomException


def save_object(file_path, obj):
    """
    Saves a Python object to the specified file path.
    """

    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        joblib.dump(obj, file_path)

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """
    Loads a saved Python object from the specified file path.
    """

    try:
        return joblib.load(file_path)

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models):
    """
    Trains and evaluates multiple regression models.

    Calculates:
    - MAE
    - RMSE
    - R2 Score

    Returns a dictionary containing all evaluation metrics.
    """

    try:

        report = {}

        y_train = np.ravel(y_train)
        y_test = np.ravel(y_test)

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            # Train model
            model.fit(X_train, y_train)

            # Generate predictions
            predictions = model.predict(X_test)

            # Calculate evaluation metrics
            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions
                )
            )

            r2 = r2_score(
                y_test,
                predictions
            )

            report[model_name] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2 Score": r2
            }

            print(f"{model_name}")
            print(f"MAE      : {mae:.2f}")
            print(f"RMSE     : {rmse:.2f}")
            print(f"R2 Score : {r2:.4f}")

        return report

    except Exception as e:
        raise CustomException(e, sys)


def save_evaluation_report(report, file_path):
    """
    Saves model evaluation metrics as a CSV file.
    """

    try:

        os.makedirs(
            os.path.dirname(file_path),
            exist_ok=True
        )

        rows = []

        for model_name, metrics in report.items():

            rows.append({
                "Model": model_name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2 Score": metrics["R2 Score"]
            })

        df = pd.DataFrame(rows)

        df = df.sort_values(
            by="R2 Score",
            ascending=False
        )

        df.to_csv(
            file_path,
            index=False
        )

        return df

    except Exception as e:
        raise CustomException(e, sys)
