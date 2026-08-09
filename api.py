from fastapi import FastAPI
from pydantic import BaseModel

from src.pipeline.predict_pipeline import PredictPipeline, CustomData

app = FastAPI(
    title="Employee Salary Prediction API",
    description="Predict employee salary using a trained ML model",
    version="1.0"
)


class Employee(BaseModel):
    Age: float
    Gender: str
    Education_Level: str
    Job_Title: str
    Years_of_Experience: float


@app.get("/")
def home():
    return {
        "message": "Employee Salary Prediction API is running!"
    }


@app.post("/predict")
def predict(data: Employee):

    custom_data = CustomData(
        Age=data.Age,
        Gender=data.Gender,
        Education_Level=data.Education_Level,
        Job_Title=data.Job_Title,
        Years_of_Experience=data.Years_of_Experience
    )

    pred_df = custom_data.get_data_as_dataframe()

    pipeline = PredictPipeline()

    prediction = pipeline.predict(pred_df)

    return {
        "Predicted Salary": round(float(prediction[0]), 2)
    }