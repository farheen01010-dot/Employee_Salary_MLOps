import streamlit as st

from src.pipeline.predict_pipeline import PredictPipeline, CustomData


# Page configuration
st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💰",
    layout="centered"
)


# Title
st.title("💰 Employee Salary Prediction")
st.write("Enter employee details to predict the expected salary.")


# Input fields
Age = st.number_input(
    "Age",
    min_value=18,
    max_value=70,
    value=28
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

Job_Title = st.text_input(
    "Job Title",
    value="Data Scientist"
)

Years_of_Experience = st.number_input(
    "Years of Experience",
    min_value=0,
    max_value=50,
    value=4
)


# Prediction button
if st.button("Predict Salary"):

    try:
        data = CustomData(
            Age=Age,
            Gender=Gender,
            Education_Level=Education_Level,
            Job_Title=Job_Title,
            Years_of_Experience=Years_of_Experience
        )

        prediction_df = data.get_data_as_dataframe()

        pipeline = PredictPipeline()

        prediction = pipeline.predict(prediction_df)

        predicted_salary = prediction[0]

        st.success(
            f"Predicted Salary: ₹{predicted_salary:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")