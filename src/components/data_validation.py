import os
import sys
from dataclasses import dataclass

import pandas as pd

from src.exception import CustomException
from src.logger import logger


@dataclass
class DataValidationConfig:
    validation_status = os.path.join(
        "artifacts",
        "validation_status.txt"
    )


class DataValidation:

    def __init__(self):
        self.validation_config = DataValidationConfig()

    def initiate_data_validation(self, train_path):

        try:

            logger.info("Starting Data Validation")

            df = pd.read_csv(train_path)

            validation_status = True

            required_columns = [
                "Age",
                "Gender",
                "Education Level",
                "Job Title",
                "Years of Experience",
                "Salary"
            ]

            logger.info("Checking required columns...")

            for column in required_columns:

                if column not in df.columns:

                    validation_status = False

                    logger.warning(f"{column} is missing")

            logger.info("Checking missing values...")

            missing_values = df.isnull().sum()

            if missing_values.sum() > 0:

                logger.warning("Missing values found")

            logger.info("Checking duplicate rows...")

            duplicate_rows = df.duplicated().sum()

            if duplicate_rows > 0:

                logger.warning(f"{duplicate_rows} duplicate rows found")

            with open(
                self.validation_config.validation_status,
                "w"
            ) as f:

                f.write(f"Validation Status : {validation_status}")

            logger.info("Data Validation Completed")

            return validation_status

        except Exception as e:
            raise CustomException(e, sys)