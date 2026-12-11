# Financial Inclusion Machine Learning Application

A production-oriented machine learning application that predicts the likelihood of an individual having a bank account based on demographic and socioeconomic information.

The project demonstrates an end-to-end machine learning workflow, from data preprocessing and model development to experiment tracking, API development, containerization, and deployment.

## Table of Contents

1. [Overview](#overview)
2. [Objectives](#objectives)
3. [Project Workflow](#project-workflow)
4. [Dataset Description](#dataset-description)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Getting Started](#getting-started)
8. [Model Development Workflow](#model-development-workflow)
9. [MLflow Experiment Tracking](#mlflow-experiment-tracking)
10. [API and Web Application](#api-and-web-application)
11. [Docker Deployment](#docker-deployment)
12. [Testing and Code Quality](#testing-and-code-quality)
13. [Responsible Use](#responsible-use)
14. [Future Improvements](#future-improvements)
15. [Author](#author)

---

## Overview

Financial inclusion remains an important development challenge across Africa, where access to formal financial services varies significantly across different populations.

This project uses machine learning to predict whether an individual has access to a bank account based on demographic, socioeconomic, and household characteristics.

Rather than being limited to an exploratory notebook, the project is structured as a deployable machine learning application with:

- A trained machine learning model.
- A FastAPI backend for serving predictions.
- A Streamlit frontend for user interaction.
- MLflow for experiment tracking and model evaluation records.
- Docker for containerizing the application.
- Automated testing and code-quality checks using GitHub Actions.

## Objectives

- Develop and evaluate machine learning models for predicting bank account ownership.
- Apply data preprocessing, feature engineering, and model optimization techniques.
- Evaluate model performance using appropriate classification metrics.
- Track machine learning experiments, parameters, metrics, and artifacts using MLflow.
- Build a REST API using FastAPI to serve model predictions.
- Develop an interactive Streamlit application.
- Containerize the application using Docker and Docker Compose.
- Implement automated testing and code-quality checks.

## Project Workflow

The project follows an end-to-end machine learning development workflow:

1. Data collection and exploration.
2. Data cleaning and preprocessing.
3. Feature engineering and selection.
4. Model training and hyperparameter optimization.
5. Model evaluation and threshold selection.
6. Experiment tracking using MLflow.
7. Model serialization and persistence.
8. API development using FastAPI.
9. Frontend development using Streamlit.
10. Docker containerization and deployment.
11. Automated testing and code-quality checks.

## Dataset Description

The project uses the Financial Inclusion in Africa dataset from Zindi.

**Dataset source:** [Financial Inclusion in Africa – Zindi](https://zindi.world/competitions/financial-inclusion-in-africa)

The dataset contains demographic and socioeconomic information about individuals across selected African countries.

### Target Variable

The target variable is `bank_account`, which indicates whether an individual has access to a bank account.

| Value | Description |
|---|---|
| 1 | Has a bank account |
| 0 | Does not have a bank account |

The objective is to build a classification model that predicts the likelihood of an individual having a bank account.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Experiment Tracking | MLflow |
| API Development | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Model Persistence | Joblib |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |
| Code Quality | Ruff |
| Environment and Dependency Management | uv |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |

## Project Structure

```text
project_financial_inclusion/
│
├── api/
│   └── backend.py
│
├── frontend/
│   └── app.py
│
├── models/
│   └── xgb_model3.joblib
│
├── notebooks/
│   └── model_development.ipynb
│
├── tests/
│   ├── test_api.py
│   └── ...
│
├── .github/
│   └── workflows/
│       └── ...
│
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── docker-compose.prod.yml
├── pyproject.toml
├── uv.lock
├── .dockerignore
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

Ensure the following tools are installed:

- Python 3.14 or compatible project version.
- uv.
- Git.
- Docker Desktop or Docker Engine.
- Docker Compose.

### Clone the Repository

```bash
git clone https://github.com/michaelaboagye2527/financial-inclusion-machine-learning-model.git

cd project_financial_inclusion
```

### Install Dependencies

```bash
uv sync --all-groups
```

### Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Run the Application Locally

Start the FastAPI backend:

```bash
uv run uvicorn api.backend:app --reload
```

Start the Streamlit frontend in another terminal:

```bash
uv run streamlit run frontend/app.py
```

## Model Development Workflow

The model development process involved several stages to identify an appropriate classification model.

### 1. Data Preprocessing

- Handling missing values.
- Encoding categorical variables.
- Scaling numerical features where appropriate.
- Feature engineering and selection.
- Preparing training and testing datasets.

### 2. Model Development

Several classification algorithms were explored, including:

- Logistic Regression.
- XGBoost Classifier.

Hyperparameter optimization and feature selection techniques were also explored to improve model performance.

### 3. Model Evaluation

Models were evaluated using classification metrics, including:

- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Confusion Matrix.

The final model uses an XGBoost classifier with a custom classification threshold of `0.40`.

The threshold was selected as part of the model evaluation process rather than relying exclusively on the default threshold of `0.50`.

### 4. Model Persistence

The trained model is serialized using Joblib and stored for use by the FastAPI backend.

Current model artifact:

```text
models/xgb_model3.joblib
```

## MLflow Experiment Tracking

MLflow is integrated into the project to track and organize machine learning experiments.

During model development, multiple experiments can be conducted with different model configurations, hyperparameters, and classification thresholds. MLflow provides a centralized interface for recording and comparing these experiments.

### What Is Tracked?

The experiment tracking implementation records:

- **Model parameters:** Configuration and hyperparameters used during training.
- **Classification threshold:** The threshold used to convert predicted probabilities into class predictions.
- **Evaluation metrics:** Performance measurements such as precision, recall, F1-score, and ROC-AUC.
- **Confusion matrix:** A visual representation of correct and incorrect classifications.
- **Classification report:** Detailed precision, recall, and F1-score for each class.
- **Model artifacts:** Saved model files and other relevant experiment outputs.

### Tracking Experiments

A reusable tracking function is used to evaluate candidate models and log their results to MLflow.

This makes it easier to:

- Compare different model configurations.
- Monitor changes in model performance.
- Identify experiments with better evaluation results.
- Keep a record of model development decisions.
- Revisit previous experiments when improving the model.

### Viewing MLflow Experiments

To launch the MLflow tracking interface, run:

```bash
uv run mlflow ui
```

Open the following address in your browser:

```text
http://localhost:5000
```

The MLflow UI allows you to inspect recorded experiments, compare metrics, review parameters, and access logged artifacts.

**Note:** The MLflow tracking interface is currently accessed separately from the Dockerized FastAPI and Streamlit application. The tracking setup should not be confused with a remotely hosted MLflow server or an automated model deployment pipeline.

## API and Web Application

The application provides an interactive interface for generating predictions through a FastAPI backend and Streamlit frontend.

### FastAPI Backend

FastAPI exposes a REST API endpoint for making predictions.

**Endpoint:**

```text
POST /predict
```

The API accepts respondent information, validates the input, and returns the model prediction alongside its predicted probabilities.

Example request:

```json
{
    "country": "Kenya",
    "year": 2018,
    "location_type": "Urban",
    "cellphone_access": "Yes",
    "household_size": 4,
    "age_of_respondent": 30,
    "gender_of_respondent": "Male",
    "relationship_with_head": "Head of Household",
    "marital_status": "Married/Living together",
    "education_level": "Secondary education",
    "job_type": "Self employed"
}
```

The complete request requires the other respondent features defined by the API's input schema.

Example response:

```json
{
    "prediction": 0,
    "label": "Does not have a bank account",
    "probabilities": {
        "has_bank_account": 0.0221,
        "no_bank_account": 0.9779
    },
    "classification_threshold": 0.4
}
```

*The response above is illustrative.*

FastAPI also provides interactive API documentation at:

```text
http://localhost:8000/docs
```

### Streamlit Frontend

The Streamlit application provides a user-friendly interface where users can:

- Enter respondent demographic and socioeconomic information.
- Submit the information for prediction.
- View the predicted class.
- Review the model's predicted probabilities.

The frontend communicates with the FastAPI backend to retrieve predictions.

## Docker Deployment

Docker is used to package the backend and frontend into separate containers, making the application easier to run consistently across different environments.

### Docker Images

The application has two published Docker images:

**Backend:**

```text
michaelaboagye2527/financial-inclusion-backend:v1.0.0
```

**Frontend:**

```text
michaelaboagye2527/financial-inclusion-frontend:v1.0.0
```

### Run with Docker Compose

To start the application:

```bash
docker compose up -d
```

To view running containers:

```bash
docker compose ps
```

To view application logs:

```bash
docker compose logs -f
```

To stop the application:

```bash
docker compose down
```

### Access the Application

Once the containers are running:

| Service | URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| FastAPI Documentation | http://localhost:8000/docs |

### Production Compose Configuration

The production Compose configuration can be used with the published Docker images:

```bash
docker compose -f docker-compose.prod.yml up -d
```

To stop the production containers:

```bash
docker compose -f docker-compose.prod.yml down
```

### Docker Hub

The published images are available on Docker Hub:

- [Financial Inclusion Backend](https://hub.docker.com/r/michaelaboagye2527/financial-inclusion-backend)
- [Financial Inclusion Frontend](https://hub.docker.com/r/michaelaboagye2527/financial-inclusion-frontend)

### Docker and MLflow

Docker handles the packaging and execution of the FastAPI backend and Streamlit frontend.

MLflow is used separately to record and inspect model development experiments. This separation keeps model experimentation and application serving as distinct parts of the machine learning workflow.

## Testing and Code Quality

The project includes automated tests and code-quality checks to improve reliability and maintainability.

### Running Tests

```bash
uv run pytest
```

### Running Ruff Checks

```bash
uv run ruff check .
```

### Checking Code Formatting

```bash
uv run ruff format --check .
```

### GitHub Actions

GitHub Actions is used to automate quality checks when changes are pushed or pull requests are created.

The workflow includes:

- Dependency installation.
- Ruff linting.
- Code formatting checks.
- Automated tests using Pytest.

This helps identify issues before changes are merged into the main branch.

## Responsible Use

The model produces predictions based on patterns learned from the training dataset.

Its predictions should be interpreted as estimates, not definitive assessments of an individual's financial trustworthiness, creditworthiness, or eligibility for financial services.

The model should not be used as the sole basis for financial decisions. Any real-world application would require additional validation, fairness assessments, monitoring, and human oversight.

## Future Improvements

Potential areas for further development include:

- Integrating MLflow Model Registry for model version management.
- Implementing automated model promotion and deployment workflows.
- Setting up a persistent, remotely hosted MLflow tracking server.
- Adding model monitoring and data drift detection.
- Improving API security and authentication.
- Expanding automated integration and end-to-end testing.
- Deploying the application to a cloud hosting platform.

## Author

**Michael Ohene Aboagye**

Machine Learning | AI Systems | Data Engineering

- GitHub: [michaelaboagye2527](https://github.com/michaelaboagye2527)
- LinkedIn: [Michael Ohene Aboagye](https://www.linkedin.com/michaelaboagye)

