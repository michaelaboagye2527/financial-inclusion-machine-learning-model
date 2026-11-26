# Financial Inclusion Machine Learning Model

A machine learning application that predicts whether an individual is likely to have a bank account, using demographic, household, location,
and socioeconomic information from survey data.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Objectives](#objectives)
-   [Project Workflow](#project-workflow)
-   [Dataset Description](#dataset-description)
-   [Target Variable](#target-variable)
-   [Technology Stack](#technology-stack)
-   [Project Structure](#project-structure)
-   [Getting Started](#getting-started)
-   [Model Development Workflow](#model-development-workflow)
-   [API and Web Application](#api-and-web-application)
-   [Dockerization](#dockerization)
-   [CI/CD](#cicd)
-   [Google Cloud Deployment](#google-cloud-deployment)
-   [Evaluation Metrics](#evaluation-metrics)
-   [Responsible Use and Limitations](#responsible-use-and-limitations)
-   [Project Status](#project-status)
-   [Future Improvements](#future-improvements)
-   [Author](#author)

## Project Overview

Access to formal financial services can help individuals save securely, manage financial risks, and participate in economic opportunities.
However, some people remain outside the formal banking system, and financial institutions may have limited information with which to
understand their needs.

This project aims to build a machine learning application that predicts bank account ownership from survey information. The longer-term goal is
to package the selected model in a reusable, production-oriented application with an API, a user-friendly web interface,
containerization, automated testing and deployment, and cloud hosting.

The project can support analysis of financial inclusion patterns and help inform the design of accessible financial products. A prediction is
an estimate, not proof of a person's financial status or creditworthiness.

## Objectives

-   Explore and prepare survey data for machine learning.
-   Train and compare multiple classification algorithms.
-   Select a model using appropriate evaluation metrics and validation.
-   Save the trained model and preprocessing steps for reuse.
-   Expose predictions through an API.
-   Provide a web interface for submitting input data and viewing predictions.
-   Package the application and dependencies with Docker.
-   Set up CI/CD to automate quality checks and deployment.
-   Deploy the application to Google Cloud with appropriate monitoring and security.

## Project Workflow

1.  **Data preparation:** inspect the dataset, validate data types, handle missing values, examine class balance, and prepare
    categorical and numerical features.
2.  **Exploratory data analysis:** investigate distributions and relationships between the input variables and the target.
3.  **Model building:** train and compare suitable classification algorithms using a reproducible validation strategy.
4.  **Model evaluation:** compare performance using metrics suited to the task and the consequences of different errors.
5.  **Model persistence:** save the fitted preprocessing pipeline and model so they can be loaded for inference.
6.  **API development:** build an endpoint that validates input and returns a prediction.
7.  **Web interface:** provide a simple way for users to submit inputs and view results.
8.  **Containerization:** package the application in a Docker image.
9.  **CI/CD:** automate tests and build checks, and deploy approved changes.
10.  **Cloud deployment:** host the application on Google Cloud and verify reliability, security, and operational behavior.

## Dataset Description

The dataset contains survey-level information about respondents, including country, survey year, household characteristics, cellphone
access, education, and employment. Confirm the dataset's source, license, and permitted uses before redistributing it.

-----------------------------------------------------------------------

  Feature                             Description

----------------------------------- -----------------------------------

  `country`                           Country where the interviewee was located

  `year`                              Year in which the survey was conducted

  `uniqueid`                          Unique identifier for each interviewee

  `location_type`                     Type of location, such as Rural or Urban

  `cellphone_access`                  Whether the interviewee has access to a cellphone (Yes/No)

  `household_size`                    Number of people living in the household

  `age_of_respondent`                 Age of the interviewee

  `gender_of_respondent`              Gender recorded for the interviewee

  `relationship_with_head`            Relationship to the head of the household

  `marital_status`                    Marital status recorded in the  survey

  `education_level`                   Highest level of education recorded

  `job_type`                          Employment or income category recorded for the interviewee


### Data quality checks

Before training, check:

-   Missing values and unexpected categories.
-   Duplicate records and the uniqueness of `uniqueid`.
-   Valid ranges for age and household size.
-   Inconsistent labels, spelling, and capitalization.
-   Target-class distribution and possible class imbalance.
-   Whether records are repeated across years or countries.
-   Whether the split strategy could leak information between training
    and evaluation sets.



## Target Variable

The prediction target is whether the respondent has a bank account. The target column is not included in the feature list supplied above, so
confirm its exact column name and values from the actual dataset before building the pipeline.

For a binary classification task, the target is commonly encoded as two classes, such as Yes/No or 1/0. Do not assume the encoding until it has
been checked in the source data.

The model should return a predicted class and prediction probability.

## Technology Stack

The following tools are intended for the project; update this list to reflect the technologies actually implemented.

-   **Language:** Python
-   **Data analysis:** pandas, NumPy
-   **Machine learning:** scikit-learn and any additional libraries used for experiments
-   **Model persistence:** joblib 
-   **API:** FastAPI
-   **Web interface:** Streamlit 
-   **Containerization:** Docker
-   **CI/CD:** GitHub Actions 
-   **Cloud hosting:** Google Cloud
-   **Testing and code quality:** pytest, plus linting and formatting tools as appropriate

## Project Structure

A suggested repository layout is shown below. Adjust it to match your implementation.

``` text
project_financial_inclusion/
│
├── api/
│   ├── __pycache__/
│   ├── backend/
|
│── data/
│
├── frontend/
│   ├── images/
│   └── app.py
│
├── image/
│
├── models/
│
├── scripts/
│
├── training/
│   ├── __pycache__/
│   ├── .ipynb_checkpoints/
│   ├── custom_model.py
│   └── financial-inclusion-machine-learning.ipynb
│
├── .gitignore
│
└── README.md
```

```
api/	Contains the backend API implementation using FastAPI.

data/	Stores data required by the API, if applicable.

frontend/	Contains the Streamlit frontend application.

frontend/images/	Stores images and visual assets used by the frontend.

image/	Contains additional project images or visual resources.

models/	Stores trained and serialized machine learning models.

scripts/	Contains utility scripts for project execution and automation.

training/	Contains model development, experimentation and training code.

.gitignore	Specifies files and directories excluded from Git version control.

```

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/michaelaboagye2527/financial-inclusion-machine-learning-model.git

cd financial-inclusion-machine-learning-model
```


### 2. Install Dependencies

This project uses uv for Python dependency management.

If uv is not installed, install it first:

`pip install uv`

Install the project dependencies using:

`uv sync`

This command automatically creates a virtual environment (if one doesn't exist) and installs the dependencies specified in `pyproject.toml and uv.lock.`


### 4. Add the dataset

- Place the dataset in the expected local data directory or configure the project to read it from an approved storage location. 
- Do not commit private or restricted data to source control. 
- Update the training configuration to point to the correct file and target column.
- This is a suggested command; it will work only after the corresponding module and configuration have been created.



## Model Development Workflow

### Preprocessing

Use a reproducible preprocessing pipeline. Typical steps include:

-   Separating the target from the input features.
-   Splitting data into training and test sets before fitting preprocessing transformations.
-   Imputing missing numerical and categorical values.
-   Encoding categorical features.
-   Scaling numerical features when required by the chosen algorithm.
-   Keeping preprocessing and the estimator together in a scikit-learn `Pipeline`.

Fit transformations on training data only. Apply the fitted transformations to validation, test, and production data without
refitting them.

### Candidate algorithms

Potential baseline and comparison models include:

-   Logistic Regression
-   Decision Tree Classifier
-   Random Forest Classifier
-   Gradient boosting models

Algorithms are chosen based on experimental results, maintainability, inference requirements. Do not select a model based on accuracy alone.

### Evaluation

Use a held-out test set and, where appropriate, cross-validation.

Consider:

#### Metrics

-   **Precision:** among respondents predicted to have an account, the proportion who actually do.
-   **Recall:** among respondents who have an account, the proportion identified by the model.
-   **F1-score:** the harmonic mean of precision and recall.
-   **ROC-AUC:** how well scores rank positive cases above negative cases across thresholds.
-   **Confusion matrix:** counts of true positives, true negatives, false positives, and false negatives.
-   **Accuracy:** overall proportion of correct predictions; interpret carefully if the classes are imbalanced.

Record the validation approach, selected features, preprocessing choices, model parameters, random seed, and results. Report actual measured scores only after experiments have been run.

### Save the full inference pipeline

Save the fitted preprocessing and model together where possible, rather than saving the estimator alone. This helps ensure production 
predictions use the same feature transformations as training. Only load trusted model artifacts, because formats such as pickle and `joblib` can
execute code when loading untrusted files.

## API and Web Application

### API

The API should:

-   Accept a documented schema of input features.
-   Validate required fields, data types, and allowed categories.
-   Apply the same preprocessing used during training.
-   Return the predicted class and, where appropriate, a probability.
-   Return clear validation errors without exposing secrets or internal stack traces.
-   Include health/readiness checks and automated tests.

Example response shape:

``` json
{
  "prediction": 0,
  "prediction_label": "Does not have a bank account",
  "probability": {
    "has_bank_account": 0.0221,
    "no_bank_account": 0.9779
  },
  "classification_threshold":0.4
}
```



### Web interface

- The interface should make it easy to enter respondent information,
  submit a request, and understand the returned prediction. 

- It should explain that the result is an estimate and should not imply that an
  individual is financially trustworthy or eligible for credit based
  solely on this model.


## Dockerization

Dockerization is part of the planned deployment workflow. The application should be packaged so that the API, frontend, model artifact, and required dependencies can run consistently across environments.

A two-service setup is a suitable next step:

- **FastAPI backend:** serves predictions on port `8000`.
- **Streamlit frontend:** provides the user interface on port `8501` and sends requests to the backend.

The Docker and Docker Compose configuration, image publishing, and end-to-end container verification should be documented here once completed. These steps are not yet marked as completed.

## CI/CD

The intended CI/CD workflow is to run automated quality checks whenever changes are pushed to GitHub or a pull request is opened.

Planned checks include:

- Install the locked project dependencies with `uv`.
- Run Ruff checks for linting and formatting.
- Run the automated test suite with `pytest`.
- Build and verify the application image before deployment.

The CI workflow and its successful execution should be confirmed before this section is considered complete.

## Google Cloud Deployment

Google Cloud hosting is a future deployment stage. Before deployment, the containerized application should be tested end to end, the model artifact should be available to the running service, and configuration such as API URLs and environment variables should be supplied securely.

No live Google Cloud deployment is claimed at this stage.

## Evaluation Metrics

The project evaluates a binary classification model. Relevant metrics include precision, recall, F1-score, ROC-AUC, the confusion matrix, and accuracy. The final README should include measured test-set results once the evaluation has been rerun and the final model version has been confirmed.

The API currently uses a classification threshold of `0.40`. This threshold determines how predicted probabilities are converted into class predictions; it does not change the underlying predicted probabilities.

## Responsible Use and Limitations

- The output is a statistical prediction based on the information supplied to the model. It is not proof of an individual's financial status.
- The prediction should not be used on its own to determine creditworthiness, loan eligibility, or access to financial services.
- Survey data may contain sampling limitations, missing information, measurement errors, and historical patterns that do not represent every individual or current conditions.
- Model performance should be evaluated across relevant groups and monitored for changes in data and performance before any real-world use.
- Users should avoid submitting personally identifiable or confidential information unless the application has appropriate safeguards and a lawful basis for processing it.

## Project Status

The project has progressed from model experimentation toward a reusable prediction application. The following reflects the work discussed and implemented so far; items that still need verification are identified separately.

### Completed or implemented

- Developed a bank-account ownership classification model using the survey features described above.
- Saved the trained inference pipeline as a joblib artifact. The latest API version discussed loads `models/xgb_model3.joblib`.
- Implemented a custom `ThresholdXGBClassifier` wrapper to keep the prediction pipeline and its classification threshold together.
- Set the prediction threshold to `0.40`.
- Built a FastAPI `/predict` endpoint. The latest version validates input fields with Pydantic, including allowed categorical values and numeric constraints.
- Added prediction output fields for the predicted class, human-readable label, class probabilities, and the classification threshold.
- Started a Streamlit frontend implementation with form inputs for respondent information and a request to the API.
- Set up the project to use `uv` for dependency management.

### Still to verify or complete

- Run the latest API and Streamlit versions together and confirm a complete user-to-prediction workflow.
- Finalize and run automated tests for the model, API validation, and prediction responses.
- Add and verify the GitHub Actions CI workflow, including dependency installation, Ruff checks, and pytest.
- Build and test Docker images, then verify the multi-service setup with Docker Compose.
- Publish versioned container images to a registry if required.
- Deploy the application to Google Cloud and verify its availability, configuration, security, and operational behavior.
- Record final evaluation metrics from the confirmed model and test dataset.

## Future Improvements

- Add clear model evaluation results and explain the implications of the selected classification threshold.
- Improve automated test coverage for valid requests, invalid categories, missing fields, and model-loading errors.
- Add API health and readiness endpoints.
- Improve application configuration so the frontend can use the correct API URL in local, container, and cloud environments.
- Add monitoring and a process for detecting changes in incoming data and model performance.
- Review model performance across relevant demographic and geographic groups.

## Author

**Michael Ohene Aboagye**

GitHub: [michaelaboagye2527](https://github.com/michaelaboagye2527)
