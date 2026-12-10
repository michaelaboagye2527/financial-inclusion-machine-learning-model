# Financial Inclusion Machine Learning Application

A machine learning application that predicts whether an individual is likely to have a bank account, using demographic, household, location, and socioeconomic information from survey data.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Project Workflow](#project-workflow)
- [Dataset Description](#dataset-description)
- [Target Variable](#target-variable)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Model Development Workflow](#model-development-workflow)
- [API and Web Application](#api-and-web-application)
- [Docker Deployment](#docker-deployment)
- [Testing and Code Quality](#testing-and-code-quality)
- [Responsible Use](#responsible-use)
- [Future Improvements](#future-improvements)

## Project Overview

Access to formal financial services can help individuals save securely, manage financial risks, and participate in economic opportunities. However, some people remain outside the formal banking system.

This project builds a machine learning application that predicts bank account ownership from survey information. It packages the selected model in a reusable application with a FastAPI backend, Streamlit frontend, Docker containerization, automated testing, and CI/CD quality checks.

The project can support analysis of financial inclusion patterns and help inform the design of accessible financial products. A prediction is an estimate, not proof of a person's financial status or creditworthiness.

## Objectives

- Explore and prepare survey data for machine learning.
- Train and compare multiple classification algorithms.
- Select a model using appropriate evaluation metrics.
- Save the trained model and preprocessing steps for reuse.
- Expose predictions through a REST API.
- Provide a web interface for submitting input data and viewing predictions.
- Containerize the application using Docker.
- Automate quality checks and testing using GitHub Actions.
- Prepare the application for cloud deployment.

## Project Workflow

1. **Data preparation:** Inspect the dataset, validate data types, handle missing values, and prepare features.
2. **Exploratory data analysis:** Investigate distributions and relationships between input variables and the target.
3. **Model building:** Train and compare suitable classification algorithms.
4. **Model evaluation:** Compare performance using appropriate classification metrics.
5. **Model persistence:** Save the fitted model and preprocessing pipeline for inference.
6. **API development:** Build an endpoint that validates input and returns predictions.
7. **Web interface:** Provide a user-friendly interface for submitting inputs and viewing results.
8. **Containerization:** Package the application and its dependencies using Docker.
9. **CI/CD:** Automate tests and code-quality checks.
10. **Deployment:** Prepare the application for cloud hosting and operational monitoring.

## Dataset Description

The dataset contains survey-level information about respondents, including country, survey year, household characteristics, cellphone access, education, and employment.

**Dataset source:** [Financial Inclusion in Africa – Zindi](https://zindi.world/competitions/financial-inclusion-in-africa)

| Feature | Description |
|---|---|
| country | Country where the interviewee was located |
| year | Year in which the survey was conducted |
| uniqueid | Unique identifier for each interviewee |
| location_type | Type of location, such as Rural or Urban |
| cellphone_access | Whether the interviewee has cellphone access |
| household_size | Number of people living in the household |
| age_of_respondent | Age of the interviewee |
| gender_of_respondent | Gender recorded for the interviewee |
| relationship_with_head | Relationship to the head of the household |
| marital_status | Marital status recorded in the survey |
| education_level | Highest level of education recorded |
| job_type | Employment or income category |

### Data quality checks

Before training, check:

- Missing values and unexpected categories.
- Duplicate records and uniqueness of `uniqueid`.
- Valid ranges for age and household size.
- Inconsistent labels, spelling, and capitalization.
- Target-class distribution and possible class imbalance.
- Whether the split strategy could introduce data leakage.

## Target Variable

The prediction target is whether a respondent has a bank account.

This is treated as a binary classification problem. The model returns a predicted class and associated probabilities.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data analysis | pandas, NumPy |
| Machine learning | scikit-learn, XGBoost |
| Model persistence | joblib |
| API | FastAPI, Uvicorn |
| Web interface | Streamlit |
| Containerization | Docker, Docker Compose |
| Dependency management | uv |
| Testing | pytest, pytest-cov, HTTPX |
| Code quality | Ruff |
| CI/CD | GitHub Actions |
| Version control | Git, GitHub |

## Project Structure

```text
project_financial_inclusion/
│
├── .github/
│   └── workflows/
│       └── quality-checks.yml
│
├── api/
│   ├── backend.py
│   └── Dockerfile
│
├── frontend/
│   ├── images/
│   ├── app.py
│   └── Dockerfile
│
├── models/
│   ├── random_forest_model.joblib
│   ├── xgb_model2.joblib
│   └── xgb_model3.joblib
│
├── training/
│   ├── custom_model.py
│   └── financial-inclusion-machine-learning-model-v2.ipynb
│
├── tests/
│   ├── test_api.py
│   ├── test_data_quality.py
│   └── test_model.py
│
├── .github/
│   └── workflows/
│
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── docker-compose.prod.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting Started

### Prerequisites

Install the following tools:

- Python 3.14
- uv
- Git

### 1. Clone the repository

```bash
git clone https://github.com/michaelaboagye2527/financial-inclusion-machine-learning-model.git

cd financial-inclusion-machine-learning-model
```

### 2. Install uv

If uv is not installed:

```bash
pip install uv
```

### 3. Install dependencies

```bash
uv sync
```

This creates a virtual environment and installs the dependencies specified in `pyproject.toml` and `uv.lock`.

### 4. Run the application locally

Start the FastAPI backend:

```bash
uv run uvicorn api.backend:app --reload
```

In a separate terminal, start the Streamlit frontend:

```bash
uv run streamlit run frontend/app.py
```

Access the applications:

- Streamlit: http://localhost:8501
- FastAPI documentation: http://localhost:8000/docs

## Model Development Workflow

### Preprocessing

The project uses a reproducible preprocessing workflow. Typical steps include:

- Separating the target from input features.
- Splitting data into training and test sets.
- Handling missing numerical and categorical values.
- Encoding categorical variables.
- Scaling numerical features where required.
- Keeping preprocessing and the estimator together in a machine learning pipeline.

Transformations should be fitted on training data only and reused during validation, testing, and inference.

### Candidate algorithms

Candidate algorithms explored include:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient boosting models, including XGBoost

### Evaluation

The project considers several classification metrics:

- **Precision:** Proportion of positive predictions that are correct.
- **Recall:** Proportion of actual positive cases correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how well the model ranks positive cases above negative cases.
- **Confusion matrix:** Summarizes correct and incorrect classifications.
- **Accuracy:** Overall proportion of correct predictions.

The final model selection should consider the evaluation results and the consequences of different classification errors, rather than accuracy alone.

### Model persistence

The selected fitted model and preprocessing pipeline are saved using `joblib` for reuse during inference.

Only trusted model artifacts should be loaded because formats such as pickle and joblib can execute code when loading untrusted files.

## API and Web Application

### FastAPI Backend

The backend is developed using FastAPI and provides a REST API for making predictions.

The main endpoint is:

```text
POST /predict
```

The API:

- Accepts respondent information through a validated request schema.
- Checks required fields, data types, and permitted categories.
- Loads the trained machine learning model.
- Generates a prediction and class probabilities.
- Returns the prediction result as JSON.

API documentation is available at:

```text
http://localhost:8000/docs
```

Example response:

```json
{
  "prediction": 0,
  "prediction_label": "Does not have a bank account",
  "probabilities": {
    "has_bank_account": 0.0221,
    "no_bank_account": 0.9779
  },
  "classification_threshold": 0.4
}
```

*The probability values above are illustrative.*

### Streamlit Frontend

The application provides an interactive web interface built with Streamlit.

Users can:

- **Enter respondent information:** Provide demographic, household, and socioeconomic information through structured input fields.
- **Submit prediction requests:** Send completed information to the backend API.
- **View prediction results:** See the model's predicted outcome.
- **Understand prediction probabilities:** View the estimated probabilities for both classes.
- **Interpret results:** Receive clearly presented outputs rather than raw model responses.

The Streamlit frontend communicates with the FastAPI backend, which validates the inputs, loads the trained model, and returns the prediction response.

## Docker Deployment

The application is containerized using Docker. Docker packages the application code, Python dependencies, and runtime environment into containers, making the application easier to run consistently across different environments.

The project uses two separate Docker images:

- **Backend image:** Runs the FastAPI prediction service.
- **Frontend image:** Runs the Streamlit web application.

### 1. Prerequisites

Install:

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- Docker Compose (included with modern Docker Desktop installations)

Make sure Docker Desktop is running before executing the commands below.

### 2. Build and run locally with Docker Compose

From the project root directory, run:

```bash
docker compose up --build -d
```

This command:

- Builds the backend and frontend Docker images.
- Creates the application containers.
- Starts both services.
- Runs the backend health check before starting the frontend.

Check the running containers:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

Access the application:

| Service | Local URL |
|---|---|
| Streamlit frontend | http://localhost:8501 |
| FastAPI backend | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |

### 3. Stop the application

To stop and remove the containers and default Compose network:

```bash
docker compose down
```

The Docker images are not removed by this command.

### 4. Docker Hub images

The application images are published under the following Docker Hub repositories:

| Component | Docker Hub image |
|---|---|
| Backend | `michaelaboagye2527/financial-inclusion-backend:v1.0.0` |
| Frontend | `michaelaboagye2527/financial-inclusion-frontend:v1.0.0` |

Docker Hub repositories:

- [Backend image](https://hub.docker.com/r/michaelaboagye2527/financial-inclusion-backend)
- [Frontend image](https://hub.docker.com/r/michaelaboagye2527/financial-inclusion-frontend)

### 5. Run using published Docker Hub images

The project includes a separate `docker-compose.prod.yml` file configured to pull the published images instead of building them locally.

Run:

```bash
docker compose -f docker-compose.prod.yml pull
```

Then start the application:

```bash
docker compose -f docker-compose.prod.yml up -d
```

Check the services:

```bash
docker compose -f docker-compose.prod.yml ps
```

Access the application:

- Streamlit: http://localhost:8501
- FastAPI documentation: http://localhost:8000/docs

To stop the production Compose deployment:

```bash
docker compose -f docker-compose.prod.yml down
```

**Note:** These commands run the application locally using the published images. They do not make the application publicly accessible on the internet. Public access requires deployment to a suitable hosting platform.

### 6. Docker configuration files

| File | Purpose |
|---|---|
| `api/Dockerfile` | Defines how the FastAPI backend image is built. |
| `frontend/Dockerfile` | Defines how the Streamlit frontend image is built. |
| `docker-compose.yml` | Builds and runs both services locally. |
| `docker-compose.prod.yml` | Pulls and runs the published Docker Hub images. |
| `.dockerignore` | Excludes unnecessary files from the Docker build context. |

The frontend connects to the backend through the Docker Compose service name:

```text
http://backend:8000/predict
```

This allows the containers to communicate over the Compose network without relying on `localhost` inside the frontend container.

## Testing and Code Quality

The project uses pytest for automated testing and Ruff for code quality checks.

Run the tests:

```bash
uv run pytest
```

Run Ruff lint checks:

```bash
uv run ruff check .
```

Check code formatting:

```bash
uv run ruff format --check .
```

The GitHub Actions workflow automates quality checks when changes are pushed or pull requests are opened against the configured branches.

## Responsible Use

The model provides estimates based on patterns learned from historical survey data.

Its predictions should be interpreted as decision-support information, not definitive conclusions about an individual's financial circumstances.

A prediction must not be treated as a measure of financial trustworthiness, creditworthiness, or automatic eligibility for financial services. Human judgment and additional relevant information should always be considered.

## Future Improvements

Potential improvements include:

- Optimizing Docker image sizes and build efficiency.
- Deploying the containerized application to Google Cloud.
- Introducing model performance and data drift monitoring.
- Adding model experiment tracking with MLflow.
- Improving API observability and logging.
- Implementing more comprehensive integration and end-to-end tests.
- Establishing a complete automated build and deployment pipeline.

## Author

**Michael Ohene Aboagye**

- GitHub: [michaelaboagye2527](https://github.com/michaelaboagye2527)
- Project repository: [Financial Inclusion Machine Learning Application](https://github.com/michaelaboagye2527/financial-inclusion-machine-learning-model)