
import logging
import math
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline.predict_pipeline import PredictPipeline, CustomData


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
ARTIFACT_DIR = BASE_DIR / "artifacts"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = DATA_DIR / "prediction_history.csv"
EVALUATION_FILE = ARTIFACT_DIR / "model_evaluation_report.csv"


# ==================================================
# 2. LOGGING CONFIGURATION
# ==================================================

LOG_FILE = LOG_DIR / "app.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ],
    force=True
)

logger = logging.getLogger(__name__)


# ==================================================
# 3. STREAMLIT PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💰",
    layout="wide"
)


# ==================================================
# 4. APPLICATION TITLE
# ==================================================

st.title("💰 Employee Salary Prediction")

st.write(
    "Enter employee details below to predict the expected salary."
)

st.info(
    "Please provide accurate employee information "
    "to get a meaningful prediction."
)


# ==================================================
# 5. EMPLOYEE INPUT FIELDS
# ==================================================

st.header("Employee Information")

col1, col2 = st.columns(2)

with col1:

    Age = st.number_input(
        "Age",
        min_value=18,
        max_value=70,
        value=28,
        step=1
    )

    Gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    Education_Level = st.selectbox(
        "Education Level",
        [
            "Bachelor's",
            "Master's",
            "PhD",
            "High School"
        ]
    )

with col2:

    Job_Title = st.text_input(
        "Job Title",
        value="Data Scientist",
        placeholder="Example: Data Scientist"
    )

    Years_of_Experience = st.number_input(
        "Years of Experience",
        min_value=0,
        max_value=50,
        value=4,
        step=1
    )


# ==================================================
# 6. SALARY PREDICTION
# ==================================================

if st.button("Predict Salary", type="primary"):

    cleaned_job_title = Job_Title.strip()

    if not cleaned_job_title:

        logger.warning("Prediction rejected: Empty job title.")

        st.warning("Please enter a valid Job Title.")

    elif Years_of_Experience > Age - 18:

        logger.warning("Prediction rejected: Invalid experience.")

        st.warning(
            "Years of experience cannot exceed "
            "the number of years since age 18."
        )

    else:

        try:

            logger.info("Salary prediction started.")

            data = CustomData(
                Age=Age,
                Gender=Gender,
                Education_Level=Education_Level,
                Job_Title=cleaned_job_title,
                Years_of_Experience=Years_of_Experience
            )

            prediction_df = data.get_data_as_dataframe()

            pipeline = PredictPipeline()

            prediction = pipeline.predict(prediction_df)

            if prediction is None or len(prediction) == 0:

                raise ValueError("Empty prediction returned.")

            predicted_salary = float(prediction[0])

            if not math.isfinite(predicted_salary) or predicted_salary < 0:

                raise ValueError("Invalid salary prediction.")

            prediction_record = {
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Age": int(Age),
                "Gender": Gender,
                "Education": Education_Level,
                "Job Title": cleaned_job_title,
                "Experience": int(Years_of_Experience),
                "Predicted Salary": predicted_salary,
                "Status": "Success"
            }

            history_df = pd.DataFrame([prediction_record])

            history_df.to_csv(
                HISTORY_FILE,
                mode="a",
                header=not HISTORY_FILE.exists(),
                index=False
            )

            logger.info("Prediction history saved successfully.")

            logger.info("Salary prediction completed successfully.")

            st.success("Salary prediction completed!")

            st.metric(
                label="Predicted Salary",
                value=f"₹{predicted_salary:,.2f}"
            )

        except Exception:

            logger.exception("Salary prediction failed.")

            st.error(
                "Unable to generate the salary prediction. "
                "Please check your inputs or try again later."
            )


# ==================================================
# 7. MODEL PERFORMANCE DASHBOARD
# ==================================================

st.divider()

st.header("📊 Model Performance Dashboard")

if EVALUATION_FILE.exists():

    try:

        evaluation_df = pd.read_csv(EVALUATION_FILE)

        required_columns = [
            "Model",
            "MAE",
            "RMSE",
            "R2 Score"
        ]

        if not all(
            column in evaluation_df.columns
            for column in required_columns
        ):

            raise ValueError(
                "Evaluation report is missing required columns."
            )

        evaluation_df = evaluation_df.dropna(
            subset=required_columns
        )

        if evaluation_df.empty:

            st.warning("No model evaluation results available.")

        else:

            evaluation_df = evaluation_df.sort_values(
                by="R2 Score",
                ascending=False
            )

            best_model = evaluation_df.iloc[0]

            st.subheader("Best Performing Model")

            st.success(
                f"Best Model: {best_model['Model']}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "R² Score",
                f"{best_model['R2 Score']:.4f}"
            )

            col2.metric(
                "MAE",
                f"₹{best_model['MAE']:,.2f}"
            )

            col3.metric(
                "RMSE",
                f"₹{best_model['RMSE']:,.2f}"
            )

            st.caption(
                "Metrics are calculated using the held-out test dataset. "
                "Higher R² and lower MAE/RMSE are generally better."
            )

            # MODEL COMPARISON

            st.subheader("Model Comparison")

            st.bar_chart(
                evaluation_df.set_index("Model")[
                    "R2 Score"
                ]
            )

            st.subheader("Complete Evaluation Report")

            st.dataframe(
                evaluation_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = evaluation_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Model Evaluation Report",
                data=csv_data,
                file_name="model_evaluation_report.csv",
                mime="text/csv"
            )

    except Exception:

        logger.exception(
            "Model performance dashboard failed."
        )

        st.error(
            "Unable to load model evaluation results."
        )

else:

    st.warning(
        "Model evaluation report not found. "
        "Please run the training pipeline first."
    )


# ==================================================
# 8. PREDICTION ANALYTICS DASHBOARD
# ==================================================

st.divider()

st.header("📈 Prediction Analytics Dashboard")

if HISTORY_FILE.exists():

    try:

        history_df = pd.read_csv(HISTORY_FILE)

        if not history_df.empty:

            required_columns = [
                "Predicted Salary",
                "Status",
                "Date",
                "Job Title"
            ]

            if not all(
                column in history_df.columns
                for column in required_columns
            ):

                raise ValueError(
                    "Prediction history is missing required columns."
                )

            successful_df = history_df[
                history_df["Status"] == "Success"
            ].copy()

            successful_df["Predicted Salary"] = pd.to_numeric(
                successful_df["Predicted Salary"],
                errors="coerce"
            )

            successful_df = successful_df.dropna(
                subset=["Predicted Salary"]
            )

            if not successful_df.empty:

                salaries = successful_df["Predicted Salary"]

                total_predictions = len(successful_df)

                average_salary = salaries.mean()

                highest_salary = salaries.max()

                lowest_salary = salaries.min()

                col1, col2 = st.columns(2)

                col1.metric(
                    "Total Predictions",
                    total_predictions
                )

                col2.metric(
                    "Average Predicted Salary",
                    f"₹{average_salary:,.2f}"
                )

                col3, col4 = st.columns(2)

                col3.metric(
                    "Highest Predicted Salary",
                    f"₹{highest_salary:,.2f}"
                )

                col4.metric(
                    "Lowest Predicted Salary",
                    f"₹{lowest_salary:,.2f}"
                )

                st.subheader("Salary Distribution")

                st.bar_chart(
                    successful_df.set_index("Job Title")[
                        "Predicted Salary"
                    ]
                )

                st.subheader("Complete Prediction History")

                st.dataframe(
                    history_df,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = history_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="📥 Download Prediction History",
                    data=csv_data,
                    file_name="salary_prediction_history.csv",
                    mime="text/csv"
                )

            else:

                st.info(
                    "No successful predictions available for analytics."
                )

        else:

            st.info("Prediction history is currently empty.")

    except Exception:

        logger.exception(
            "Prediction analytics dashboard failed."
        )

        st.error(
            "Unable to load prediction analytics."
        )

else:

    st.info(
        "No prediction history available yet. "
        "Generate a salary prediction to view analytics."
    )


# ==================================================
# 9. APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(
    "Employee Salary Prediction | Machine Learning MLOps Project"
)
