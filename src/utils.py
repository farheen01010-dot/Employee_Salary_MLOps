import os
import sys
import joblib
import numpy as np

from sklearn.metrics import r2_score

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
    Trains multiple models and evaluates them using R² score.

    Returns:
        Dictionary containing model names and their R² scores.
    """

    try:

        report = {}

        # Convert y to 1D arrays
        y_train = np.ravel(y_train)
        y_test = np.ravel(y_test)

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            score = r2_score(y_test, predictions)

            report[model_name] = score

        return report

    except Exception as e:
        raise CustomException(e, sys)