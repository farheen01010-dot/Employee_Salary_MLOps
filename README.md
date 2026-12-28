# 💰 Employee Salary Prediction – End-to-End MLOps

An end-to-end Machine Learning project that predicts employee salaries using employee demographic and professional information. The project demonstrates data preprocessing, model training, evaluation, prediction, Docker containerisation, and cloud deployment on Render.

## 🚀 Live Demo

**Try the deployed application:**

[Employee Salary Prediction – Live on Render](https://employee-salary-mlops.onrender.com)

**Source Code:** [GitHub Repository](https://github.com/farheen01010-dot/Employee_Salary_MLOps)

## 📌 Project Overview

This application predicts employee salaries based on:

- Age
- Gender
- Education Level
- Job Title
- Years of Experience

Users enter employee details through an interactive Streamlit application and receive a predicted salary.

## ✨ Key Features

- Interactive Streamlit salary prediction application.
- End-to-end machine learning training pipeline.
- Data validation and preprocessing.
- Numerical and categorical feature transformation.
- Training and comparison of six regression algorithms.
- Automatic selection of the best-performing model.
- Model evaluation using MAE, RMSE and R².
- Model Performance Dashboard.
- Prediction Analytics Dashboard.
- Prediction history and CSV export.
- Logging and exception handling.
- Docker containerisation.
- GitHub Actions CI workflow.
- Cloud deployment using Render.

## 🤖 Model Training and Evaluation

The project compares six regression algorithms:

1. Linear Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost
6. CatBoost

**Evaluation results**

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 11,694.62 | 18,808.91 | 0.8524 |
| Decision Tree | 11,933.33 | 22,218.61 | 0.7941 |
| Random Forest | 9,956.67 | 17,212.94 | 0.8764 |
| Gradient Boosting | 10,784.07 | 17,994.91 | 0.8649 |
| XGBoost | 9,919.77 | 16,508.08 | 0.8863 |
| **CatBoost** | **9,628.98** | **15,848.36** | **0.8952** |

**Best Model: CatBoost**

- MAE: 9,628.98
- RMSE: 15,848.36
- R² Score: 0.8952

CatBoost achieved the best results among the six evaluated models on the current test split.

*Note: R² of 0.8952 means the model explains approximately 89.52% of the variance in the test dataset. It is not an accuracy percentage.*

## 📊 Application Dashboards

### 1. Employee Salary Prediction
Enter employee information and generate a salary prediction.

### 2. Model Performance Dashboard
- Compare six regression models.
- View MAE, RMSE and R² scores.
- Identify the best-performing model.
- Download the model evaluation report.

### 3. Prediction Analytics Dashboard
- View total predictions.
- Analyse average, highest and lowest predicted salaries.
- Visualise salary predictions.
- Review prediction history.
- Download prediction history as CSV.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | CatBoost, Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Frontend | Streamlit |
| API | FastAPI |
| Model Serialization | Joblib |
| Containerisation | Docker |
| CI/CD | GitHub Actions |
| Cloud Deployment | Render |
| Configuration | YAML |
| Version Control | Git, GitHub |

## 🔄 Machine Learning Workflow

1. Data Ingestion
2. Data Validation
3. Data Transformation
4. Feature Engineering and Preprocessing
5. Model Training
6. Model Evaluation
7. Best Model Selection
8. Model Serialization
9. Prediction Pipeline
10. Streamlit Application
11. Docker Containerisation
12. Cloud Deployment

## 🏗️ Project Structure

```text
Employee_Salary_MLOps/
│
├── .github/
│   └── workflows/
│
├── artifacts/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   └── model_evaluation_report.csv
│
├── config/
├── data/
├── notebook/
│
├── src/
│   ├── components/
│   ├── pipeline/
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── app.py
├── api.py
├── main.py
├── predict.py
├── requirements.txt
├── Dockerfile
├── setup.py
├── test_logger.py
└── test_prediction.py
```

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/farheen01010-dot/Employee_Salary_MLOps.git
```

### 2. Navigate to the project

```bash
cd Employee_Salary_MLOps
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
python -m streamlit run app.py
```

Open the local URL provided by Streamlit.

*Note: The trained model and preprocessor files must be available in the `artifacts/` directory.*

## 🐳 Run with Docker

### Build the Docker image

```bash
docker build -t employee-salary-prediction .
```

### Run the container

```bash
docker run -p 8501:8501 employee-salary-prediction
```

Open:

```text
http://localhost:8501
```

## ☁️ Deployment

The application is deployed on **Render using Docker**.

<https://employee-salary-mlops.onrender.com>

The live application provides salary prediction, model performance comparison and prediction analytics.

## 🧪 Testing

The repository includes:

- `test_prediction.py`
- `test_logger.py`

These cover prediction and logging components.

## 🔮 Future Improvements

- Integrate a persistent database for prediction history.
- Add automated model retraining.
- Implement model drift monitoring.
- Add more advanced model explainability.
- Improve prediction monitoring and observability.

## 👩‍💻 Author

**Farheen**

- GitHub: [farheen01010-dot](https://github.com/farheen01010-dot)
- LinkedIn: [Farheen](https://www.linkedin.com/in/farheen-41a559246/)

---

⭐ If you find this project useful, consider giving the repository a star!
