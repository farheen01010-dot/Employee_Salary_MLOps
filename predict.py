from src.pipeline.predict_pipeline import PredictPipeline, CustomData


if __name__ == "__main__":

    data = CustomData(
        Age=30,
        Gender="Male",
        Education_Level="Master's",
        Job_Title="Data Analyst",
        Years_of_Experience=5
    )

    pred_df = data.get_data_as_dataframe()

    print("\nInput Data:")
    print(pred_df)

    pipeline = PredictPipeline()

    prediction = pipeline.predict(pred_df)

    print("\nPredicted Salary:")
    print(f"${prediction[0]:,.2f}")