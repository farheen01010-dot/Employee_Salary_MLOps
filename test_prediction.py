from src.pipeline.predict_pipeline import PredictPipeline, CustomData


data = CustomData(
    Age=28,
    Gender="Male",
    Education_Level="Bachelor's",
    Job_Title="Data Scientist",
    Years_of_Experience=4
)

prediction_df = data.get_data_as_dataframe()

print("\nInput Data:")
print(prediction_df)

pipeline = PredictPipeline()

prediction = pipeline.predict(prediction_df)

print("\nPredicted Salary:")
print(prediction)