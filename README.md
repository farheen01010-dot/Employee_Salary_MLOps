# 💰 Employee Salary Prediction – MLOps Project

An end-to-end Machine Learning application that predicts employee salaries based on demographic and professional information. The project demonstrates the ML workflow, data preprocessing, model training, prediction pipeline, Docker containerization, and cloud deployment.

## 🚀 Live Demo

**Try the application:** [Employee Salary Prediction](https://employee-salary-mlops.onrender.com)

**Source Code:** [GitHub Repository](https://github.com/farheen01010-dot/Employee_Salary_MLOps)

## 📌 Project Overview

This project uses a machine learning pipeline to estimate employee salaries from the following input features:

- Age
- Gender
- Education Level
- Job Title
- Years of Experience

Users enter employee information through an interactive Streamlit interface and receive a predicted salary.

## ✨ Key Features

- Interactive Streamlit web application.
- Machine learning prediction pipeline.
- Numerical and categorical data preprocessing.
- Missing-value imputation.
- Feature scaling and one-hot encoding.
- Trained model and preprocessor loading.
- Docker-based containerization.
- Cloud deployment on Render.
- Logging and exception-handling components.
- Prediction and logging test files.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | CatBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Frontend | Streamlit |
| Model Serialization | Pickle / Joblib |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Cloud Deployment | Render |
| Testing | Python |

## ⚙️ Machine Learning Workflow

The project follows these stages:

1. Data Ingestion
2. Data Validation
3. Data Transformation
4. Numerical and categorical preprocessing
5. Model Training
6. Model Serialization
7. Prediction Pipeline
8. Streamlit Application
9. Docker Containerization
10. Cloud Deployment

## 🏗️ Project Structure

```text
Employee_Salary_MLOps/
│
├── .github/
│   └── workflows/
│
├── artifacts/
│   ├── model.pkl
│   └── preprocessor.pkl
│
├── config/
├── data/
├── notebook/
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
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the Streamlit application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

**Note:** The trained model and preprocessor files must be available in the `artifacts/` directory.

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

The application is deployed using Render with Docker.

Live application:

https://employee-salary-mlops.onrender.com

## 🧪 Testing

The repository includes:

- `test_prediction.py`
- `test_logger.py`

These files are intended for testing prediction and logging functionality.

## 🔮 Future Improvements

- Add prediction history.
- Improve input validation and error handling.
- Display model evaluation metrics such as MAE, RMSE and R².
- Add model monitoring and prediction logging.
- Improve the Streamlit dashboard.
- Implement automated model retraining.

## 👩‍💻 Author

**Farheen**

- GitHub: [farheen01010-dot](https://github.com/farheen01010-dot)
- LinkedIn: [Farheen](https://www.linkedin.com/in/farheen-41a559246/)

---

If you find this project useful, consider giving the repository a ⭐.
