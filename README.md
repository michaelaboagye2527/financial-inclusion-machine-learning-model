# Financial Inclusion Machine Learning Application

A production-oriented machine learning application that predicts whether an individual is likely to have a bank account using demographic, household, location, and socioeconomic information.

The application combines a trained XGBoost classification model, a FastAPI prediction backend, and a Streamlit frontend. It is containerized with Docker and Docker Compose, with versioned images published to Docker Hub.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Model Development](#model-development)
- [Model Evaluation](#model-evaluation)
- [API and Web Application](#api-and-web-application)
- [Getting Started](#getting-started)
- [Dockerization](#dockerization)
- [Docker Hub Images](#docker-hub-images)
- [Testing](#testing)
- [CI/CD](#cicd)
- [Responsible Use and Limitations](#responsible-use-and-limitations)
- [Project Status](#project-status)
- [Future Improvements](#future-improvements)
- [Author](#author)

## Project Overview

Access to formal financial services plays an important role in economic participation and financial security. However, many individuals remain outside the formal banking system.

This project develops a machine learning application that predicts bank account ownership using survey information, including demographic characteristics, household information, education, employment, and access to mobile phones.

The project goes beyond model development by implementing an application that makes the trained model accessible through an API and a user-friendly web interface.

The application follows a production-oriented workflow involving model development, API development, automated testing, containerization, and image publishing.

## Objectives

- Explore and prepare financial inclusion survey data.
- Develop and evaluate classification models.
- Build a reusable machine learning prediction pipeline.
- Expose predictions through a REST API using FastAPI.
- Develop an interactive frontend using Streamlit.
- Validate incoming prediction requests using Pydantic.
- Containerize the application using Docker.
- Manage multiple application services using Docker Compose.
- Publish versioned Docker images to Docker Hub.
- Implement automated testing and CI/CD practices.

## System Architecture

The application uses a two-service architecture.

```text
                  USER
                    |
                    v
          STREAMLIT FRONTEND
             Port 8501
                    |
                    | HTTP Request
                    v
             FASTAPI BACKEND
                Port 8000
                    |
                    v
          INPUT VALIDATION
              Pydantic
                    |
                    v
          TRAINED XGBOOST MODEL
             xgb_model3.joblib
                    |
                    v
           PREDICTION RESPONSE
                    |
                    v
          STREAMLIT FRONTEND
                    |
                    v
             USER RESULTS
```

### Application services

**1. FastAPI Backend**

- Loads the trained XGBoost model.
- Accepts prediction requests through the `/predict` endpoint.
- Validates incoming data using Pydantic.
- Returns the predicted class, prediction label, probabilities, and classification threshold.

**2. Streamlit Frontend**

- Provides an interactive form for entering respondent information.
- Sends prediction requests to the FastAPI backend.
- Displays the predicted bank account ownership class.
- Displays prediction probabilities and the classification threshold.

**3. Docker**

- Packages the backend and frontend into separate images.
- Provides consistent application environments.
- Uses Docker Compose to manage both services.
- Enables the application to run on different machines without manually installing project dependencies.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.14 |
| Data manipulation | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Model persistence | Joblib |
| API development | FastAPI, Uvicorn |
| Data validation | Pydantic |
| Frontend | Streamlit |
| Dependency management | uv |
| Testing | Pytest, HTTPX |
| Code quality | Ruff |
| Containerization | Docker |
| Container orchestration | Docker Compose |
| Container registry | Docker Hub |
| Version control | Git, GitHub |
| CI/CD | GitHub Actions |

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
│   │   └── banner1.png
│   ├── app.py
│   └── Dockerfile
│
├── models/
│   ├── random_forest_model.joblib
│   ├── xgb_model2.joblib
│   └── xgb_model3.joblib
│
├── tests/
│   ├── test_api.py
│   ├── test_data_quality.py
│   └── test_model.py
│
├── training/
│   ├── custom_model.py
│   └── financial-inclusion-machine-learning-model-v2.ipynb
│
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── docker-compose.prod.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Model Development

The project uses supervised machine learning to solve a binary classification problem.

The target variable represents whether an individual has a bank account.

### Model development workflow

1. Data exploration and understanding.
2. Data quality assessment and validation.
3. Feature preparation and preprocessing.
4. Model training and experimentation.
5. Hyperparameter tuning and model evaluation.
6. Selection and persistence of the trained model.
7. Integration of the trained model into the FastAPI backend.

### Models experimented with

- Logistic Regression
- Random Forest
- XGBoost

The currently deployed model artifact is:

`models/xgb_model3.joblib`

A custom `ThresholdXGBClassifier` wrapper is used to apply a classification threshold of `0.40`.

### Classification threshold

The application uses a threshold of 0.40 when converting predicted probabilities into binary predictions.

This means that the model uses its configured threshold rather than relying on the default classification threshold of 0.50.

## Model Evaluation

The project considers multiple classification metrics rather than relying exclusively on accuracy.

| Model / Experiment | F1-score | Recall | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression baseline | 0.50 | 0.75 | 0.77 |
| Final XGBoost experiment | 0.52 | — | 0.70 |

The final XGBoost experiment improved the F1-score compared with the Logistic Regression baseline, although its ROC-AUC was lower.

The choice of classification threshold and evaluation metric should therefore be considered in the context of the application's objectives and the consequences of false predictions.

## API and Web Application

### FastAPI Backend

The backend is implemented in:

`api/backend.py`

It exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Generate a bank account ownership prediction |

API documentation is available through Swagger UI:

`http://localhost:8000/docs`

### Input validation

Pydantic validates incoming prediction requests.

Validation includes:

- Allowed countries: Rwanda, Tanzania, Kenya, Uganda.
- Survey years: 2016, 2017, 2018.
- Valid categorical values for respondent information.
- Household size between 1 and 21.
- Respondent age between 16 and 100.
- Rejection of unexpected additional input fields.

### Prediction response

The API returns:

```json
{
  "prediction": 1,
  "prediction_label": "Has a bank account",
  "probabilities": {
    "has_bank_account": 0.75,
    "no_bank_account": 0.25
  },
  "classification_threshold": 0.40
}
```

The values above are illustrative.

### Streamlit Frontend

The frontend is implemented in:

`frontend/app.py`

Users can enter respondent information through an interactive form and submit it for prediction.

The application displays:

- Predicted classification.
- Human-readable prediction label.
- Probability of having a bank account.
- Probability of not having a bank account.
- Classification threshold.

The frontend communicates with the backend through an environment-configurable API URL.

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

If uv is not installed, follow the official installation instructions:

https://docs.astral.sh/uv/getting-started/installation/

### 3. Install project dependencies

```bash
uv sync --locked
```

This creates the virtual environment and installs dependencies from the project configuration and lockfile, including development dependencies.

### 4. Run the FastAPI backend

Open a terminal from the project root:

```bash
uv run uvicorn api.backend:app --reload
```

Backend URL:

`http://localhost:8000`

API documentation:

`http://localhost:8000/docs`

### 5. Run the Streamlit frontend

Open another terminal from the project root:

```bash
uv run streamlit run frontend/app.py
```

Frontend URL:

`http://localhost:8501`

## Dockerization

The application is containerized using Docker, with separate images for the backend and frontend.

### Docker architecture

| Service | Responsibility | Port |
|---|---|---|
| Backend | FastAPI prediction API | 8000 |
| Frontend | Streamlit user interface | 8501 |

### Docker configuration files

The project includes:

- `api/Dockerfile` – builds the FastAPI backend image.
- `frontend/Dockerfile` – builds the Streamlit frontend image.
- `docker-compose.yml` – builds and runs the application locally.
- `docker-compose.prod.yml` – pulls and runs published Docker Hub images.
- `.dockerignore` – excludes unnecessary files from Docker build contexts.

### Build Docker images locally

From the project root:

```bash
docker compose build
```

### Start the application

```bash
docker compose up -d
```

### Check running containers

```bash
docker compose ps
```

### View application logs

```bash
docker compose logs -f
```

### Stop the application

```bash
docker compose down
```

### Access the containerized application

**Streamlit Frontend:**

http://localhost:8501

**FastAPI Documentation:**

http://localhost:8000/docs

### Production deployment using Docker Compose

The production Compose configuration uses the published Docker Hub images instead of building images locally.

Pull the images:

```bash
docker compose -f docker-compose.prod.yml pull
```

Start the application:

```bash
docker compose -f docker-compose.prod.yml up -d
```

Verify the containers:

```bash
docker compose -f docker-compose.prod.yml ps
```

View production logs:

```bash
docker compose -f docker-compose.prod.yml logs -f
```

Stop the production containers:

```bash
docker compose -f docker-compose.prod.yml down
```

The frontend communicates with the backend through Docker Compose service discovery:

`http://backend:8000/predict`

The backend also has a health check, and the frontend waits for the backend to become healthy before starting.

## Docker Hub Images

The application images are published to Docker Hub under the following repositories.

### Backend Image

Repository:

https://hub.docker.com/r/michaelaboagye2527/financial-inclusion-backend

Image:

```bash
docker pull michaelaboagye2527/financial-inclusion-backend:v1.0.0
```

### Frontend Image

Repository:

https://hub.docker.com/r/michaelaboagye2527/financial-inclusion-frontend

Image:

```bash
docker pull michaelaboagye2527/financial-inclusion-frontend:v1.0.0
```

### Published image versions

| Image | Version |
|---|---|
| Financial Inclusion Backend | `v1.0.0` |
| Financial Inclusion Frontend | `v1.0.0` |

These images can be pulled and run on another machine with Docker installed.

Docker Hub profile:

https://hub.docker.com/u/michaelaboagye2527

## Testing

The project uses Pytest for automated testing.

Tests are organized into:

| Test file | Purpose |
|---|---|
| `tests/test_api.py` | API endpoint and request validation tests |
| `tests/test_data_quality.py` | Data quality validation tests |
| `tests/test_model.py` | Model-related tests |

Run the complete test suite:

```bash
uv run pytest
```

Run tests with coverage:

```bash
uv run pytest --cov
```

Run Ruff linting:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

## CI/CD

The project uses GitHub Actions to automate software quality checks.

The workflow includes:

- Python environment setup.
- uv dependency installation.
- Locked dependency verification.
- Ruff linting and formatting checks.
- Automated testing with Pytest.

The objective is to identify code quality and testing issues before changes are integrated into the main project.

## Responsible Use and Limitations

The model produces statistical estimates based on the information supplied. Its predictions should be interpreted carefully.

- A prediction is not proof that an individual has or does not have a bank account.
- The output should not independently determine creditworthiness, loan eligibility, or access to financial services.
- Survey data may contain sampling limitations, missing information, and historical biases.
- Model performance may vary across countries, demographic groups, and time periods.
- Further evaluation and monitoring are necessary before real-world financial decision-making applications.
- Personally identifiable or confidential information should not be submitted without appropriate privacy and security safeguards.

## Project Status

### Completed

-  Data exploration and machine learning experimentation.
-  Classification model development.
-  Trained model persistence using Joblib.
-  Custom classification threshold implementation.
-  FastAPI prediction backend.
-  Pydantic request validation.
-  Streamlit frontend.
-  Prediction probability display.
-  uv dependency management and lockfile.
-  Automated test suite.
-  GitHub Actions quality checks.
-  Backend Dockerfile.
-  Frontend Dockerfile.
-  Docker Compose configuration.
-  Separate backend and frontend Docker images.
-  Docker Hub image publishing.
-  Production Docker Compose configuration.
-  Successful container startup and application verification.

### Future deployment and improvements

-  Deploy the application to a public cloud hosting platform.
-  Establish a permanent public application URL.
-  Optimize Docker image sizes.
-  Introduce model monitoring and data drift detection.
-  Improve model evaluation across demographic and geographic groups.
-  Implement a more comprehensive production monitoring strategy.

## Future Improvements

Potential improvements include:

1. **Model monitoring:** Monitor prediction performance and identify data or concept drift.
2. **Model versioning:** Introduce MLflow for experiment tracking, model registry, and model lifecycle management.
3. **Docker optimization:** Reduce image sizes and improve build efficiency.
4. **Cloud deployment:** Deploy the containerized application to a cloud environment.
5. **CI/CD enhancement:** Automate Docker image builds, tagging, and publishing through GitHub Actions.
6. **Observability:** Introduce structured logging, application monitoring, and operational metrics.
7. **Model evaluation:** Improve validation and assess performance across relevant population groups.

## Author

**Michael Ohene Aboagye**

GitHub: https://github.com/michaelaboagye2527

Project Repository:

https://github.com/michaelaboagye2527/financial-inclusion-machine-learning-model
