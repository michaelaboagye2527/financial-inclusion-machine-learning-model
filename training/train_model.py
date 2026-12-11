
# ============================================================
# FINANCIAL INCLUSION MACHINE LEARNING PROJECT
# Model Training, Evaluation and MLflow Experiment Tracking
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES AND PROJECT CONFIGURATION
# ============================================================

import sys
import tempfile
import joblib
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier

from training.custom_model import ThresholdXGBClassifier
from training.experiments.mlflow_config import MLFLOW_DB_PATH


# Determine project root from this script's location
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Project directories
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# Create models directory if it doesn't exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Data directory:", DATA_DIR)
print("Model directory:", MODEL_DIR)
print("Data files:", list(DATA_DIR.iterdir()))

# MLflow configuration
# Project-specific imports
from training.custom_model import ThresholdXGBClassifier
from training.experiments.mlflow_config import MLFLOW_DB_PATH

print("MLflow tracking URI:", mlflow.get_tracking_uri())

experiment = mlflow.get_experiment_by_name(
    "financial-inclusion-bank-account-prediction"
)

print("MLflow experiment:", experiment.name)

RANDOM_STATE = 42
TEST_SIZE = 0.30
FINAL_THRESHOLD = 0.40


# ============================================================
# 2. LOAD DATA
# ============================================================

train_set = pd.read_csv(DATA_DIR / "Train.csv")
test_set = pd.read_csv(DATA_DIR / "Test.csv")

print("Training dataset shape:", train_set.shape)
print("Test dataset shape:", test_set.shape)

print("\nTraining dataset information:")
train_set.info()

print("\nFirst five records:")
print(train_set.head())

print("\nMissing values:")
print(train_set.isnull().sum())


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\nTarget distribution:")
print(train_set["bank_account"].value_counts())

print("\nTarget distribution (%):")
print(
    train_set["bank_account"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nNumerical descriptive statistics:")
print(
    train_set[
        ["household_size", "age_of_respondent"]
    ].describe()
)

print("\nCategorical feature distributions:")

categorical_features = [
    "country",
    "year",
    "location_type",
    "cellphone_access",
    "gender_of_respondent",
    "relationship_with_head",
    "marital_status",
    "education_level",
    "job_type",
]

for column in categorical_features:
    print(f"\n{column}")
    print(train_set[column].value_counts())


# ============================================================
# 4. FEATURE SELECTION AND TARGET SEPARATION
# ============================================================

FEATURE_COLUMNS = [
    "country",
    "year",
    "location_type",
    "cellphone_access",
    "household_size",
    "age_of_respondent",
    "gender_of_respondent",
    "relationship_with_head",
    "marital_status",
    "education_level",
    "job_type",
]

NUMERIC_FEATURES = [
    "household_size",
    "age_of_respondent",
]

CATEGORICAL_FEATURES = [
    "country",
    "year",
    "location_type",
    "cellphone_access",
    "gender_of_respondent",
    "relationship_with_head",
    "marital_status",
    "education_level",
    "job_type",
]

# Validate required columns
required_columns = FEATURE_COLUMNS + ["bank_account"]

missing_columns = set(required_columns) - set(train_set.columns)

if missing_columns:
    raise ValueError(
        f"Missing required training columns: {missing_columns}"
    )

# Separate independent and dependent variables
X = train_set[FEATURE_COLUMNS].copy()

# Encode target: No = 0, Yes = 1
target_mapping = {"No": 0, "Yes": 1}

y = train_set["bank_account"].map(target_mapping)

if y.isnull().any():
    raise ValueError(
        "Unexpected target values found. Check bank_account categories."
    )

y = y.astype(int)

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)
print("Target classes:", target_mapping)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)

print("\nTraining features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True))


# ============================================================
# 6. DATA PREPROCESSING PIPELINE
# ============================================================

# Numerical preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ]
)

# Combine numerical and categorical transformations
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            NUMERIC_FEATURES,
        ),
        (
            "cat",
            categorical_transformer,
            CATEGORICAL_FEATURES,
        ),
    ]
)


# ============================================================
# 7. BASELINE MODEL - LOGISTIC REGRESSION
# ============================================================

ml_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

ml_pipeline.fit(X_train, y_train)

predictions1 = ml_pipeline.predict(X_test)

print("\nBASELINE LOGISTIC REGRESSION")
print(classification_report(y_test, predictions1))


# ============================================================
# 8. HYPERPARAMETER TUNING - GRIDSEARCHCV
# ============================================================

pipeline_01 = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=2000),
        ),
    ]
)

param_grid = [
    {
        "classifier": [LogisticRegression(max_iter=2000)],
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
    },
    {
        "classifier": [
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                class_weight="balanced",
            )
        ],
        "classifier__n_estimators": [50, 100, 200],
        "classifier__max_depth": [None, 10, 20],
    },
]

grid_search = GridSearchCV(
    estimator=pipeline_01,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1,
)

grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_

predictions2 = best_pipeline.predict(X_test)

print("\nGRIDSEARCHCV RESULTS")
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1:", grid_search.best_score_)
print(classification_report(y_test, predictions2))


# ============================================================
# 9. FEATURE SELECTION - RFECV
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

mixed_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "select",
            RFECV(
                estimator=LogisticRegression(max_iter=5000),
                step=1,
                cv=cv,
                scoring="f1",
                min_features_to_select=5,
                n_jobs=-1,
            ),
        ),
        (
            "model",
            LogisticRegression(
                max_iter=3000,
            ),
        ),
    ]
)

mixed_pipeline.fit(X_train, y_train)

predictions3 = mixed_pipeline.predict(X_test)

print("\nLOGISTIC REGRESSION WITH RFECV")
print(classification_report(y_test, predictions3))

print(
    "Selected feature count:",
    mixed_pipeline.named_steps["select"].n_features_,
)


# ============================================================
# 10. ENSEMBLE MODEL - RANDOM FOREST
# ============================================================

ml_pipeline2 = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

ml_pipeline2.fit(X_train, y_train)

predictions4 = ml_pipeline2.predict(X_test)

print("\nRANDOM FOREST")
print(classification_report(y_test, predictions4))


# ============================================================
# 11. ENSEMBLE MODEL - BASELINE XGBOOST
# ============================================================

ml_pipeline3 = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

ml_pipeline3.fit(X_train, y_train)

predictions5 = ml_pipeline3.predict(X_test)

print("\nBASELINE XGBOOST")
print(classification_report(y_test, predictions5))


# ============================================================
# 12. TUNED XGBOOST - CLASS WEIGHT EXPERIMENT
# ============================================================

ml_pipeline4 = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                scale_pos_weight=0.16,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

ml_pipeline4.fit(X_train, y_train)

predictions6 = ml_pipeline4.predict(X_test)

print("\nXGBOOST WITH SCALE_POS_WEIGHT=0.16")
print(classification_report(y_test, predictions6))


# ============================================================
# 13. FINAL XGBOOST MODEL - CUSTOM CLASSIFICATION THRESHOLD
# ============================================================

ml_pipeline5 = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

ml_pipeline5.fit(X_train, y_train)

# Obtain prediction probabilities
final_probabilities = ml_pipeline5.predict_proba(X_test)[:, 1]

# Apply custom threshold
final_predictions = (
    final_probabilities >= FINAL_THRESHOLD
).astype(int)

# Wrap the trained pipeline
final_model = ThresholdXGBClassifier(
    trained_pipeline=ml_pipeline5,
    threshold=FINAL_THRESHOLD,
)

print("\nFINAL XGBOOST MODEL - THRESHOLD 0.40")

print(
    classification_report(
        y_test,
        final_predictions,
    )
)


# ============================================================
# 14. REUSABLE MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    threshold=0.5,
):
    """
    Evaluate a trained binary classification model.
    """

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            probabilities,
        ),
    }

    return {
        "metrics": metrics,
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }


# ============================================================
# 15. REUSABLE MLFLOW EXPERIMENT TRACKING FUNCTION
# ============================================================


def track_model(
    model,
    model_name,
    X_test,
    y_test,
    threshold=0.5,
    artifact_model=None,
    additional_params=None,
):
    """
    Evaluate and track a candidate model in MLflow.

    Tracks:
        - Model parameters
        - Classification threshold
        - Evaluation metrics
        - Confusion matrix
        - Classification report
        - Trained model Joblib artifact
    """

    evaluation = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        threshold=threshold,
    )

    metrics = evaluation["metrics"]

    with mlflow.start_run(run_name=model_name):

        # 1. Model identification
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("model_type", type(model).__name__)
        mlflow.set_tag("project", "financial-inclusion")

        # 2. Log training configuration
        mlflow.log_params({
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "training_samples": len(X_train),
            "validation_samples": len(X_test),
            "number_of_features": X_train.shape[1],
        })

        # 3. Log classification threshold
        mlflow.log_param(
            "classification_threshold",
            threshold,
        )

        # 4. Extract estimator from pipeline
        if hasattr(model, "named_steps"):
            estimator = next(
                (
                    model.named_steps[name]
                    for name in ("classifier", "model")
                    if name in model.named_steps
                ),
                model,
            )
        else:
            estimator = model

        mlflow.log_param(
            "estimator",
            type(estimator).__name__,
        )

        # 5. Log estimator hyperparameters
        if hasattr(estimator, "get_params"):
            params = estimator.get_params(deep=False)

            valid_params = {
                key: value
                for key, value in params.items()
                if isinstance(value, (str, int, float, bool))
            }

            if valid_params:
                mlflow.log_params(valid_params)

        # 6. Log additional experiment parameters
        if additional_params:
            mlflow.log_params(additional_params)

        # 7. Log evaluation metrics
        mlflow.log_metrics(metrics)

        # 8. Log confusion matrix
        mlflow.log_dict(
            {
                "labels": ["No", "Yes"],
                "matrix": evaluation["confusion_matrix"].tolist(),
            },
            "evaluation/confusion_matrix.json",
        )

        # 9. Log classification report
        mlflow.log_dict(
            evaluation["classification_report"],
            "evaluation/classification_report.json",
        )

        # 10. Save model artifact using Joblib
        model_to_save = (
            artifact_model
            if artifact_model is not None
            else model
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "model.joblib"

            joblib.dump(
                model_to_save,
                artifact_path,
            )

            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="model",
            )

        # 11. Display tracking information
        print(f"\nMLflow tracking completed: {model_name}")
        print("Metrics:", metrics)
        print("Run ID:", mlflow.active_run().info.run_id)

    return metrics



# ============================================================
# 16. TRACK ALL CANDIDATE MODELS
# ============================================================

candidate_models = {
    "logistic-regression-baseline": {
        "model": ml_pipeline,
        "threshold": 0.50,
    },

    "gridsearch-best-model": {
        "model": best_pipeline,
        "threshold": 0.50,
        "additional_params": {
            "best_cv_f1": float(grid_search.best_score_),
        },
    },

    "logistic-regression-rfecv": {
        "model": mixed_pipeline,
        "threshold": 0.50,
        "additional_params": {
            "selected_features": int(
                mixed_pipeline.named_steps["select"].n_features_
            ),
        },
    },

    "random-forest": {
        "model": ml_pipeline2,
        "threshold": 0.50,
    },

    "xgboost-baseline": {
        "model": ml_pipeline3,
        "threshold": 0.50,
    },

    "xgboost-scale-pos-weight-016": {
        "model": ml_pipeline4,
        "threshold": 0.50,
    },

    "xgboost-final-threshold-040": {
        "model": ml_pipeline5,
        "threshold": FINAL_THRESHOLD,
        "artifact_model": final_model,
    },
}

experiment_results = {}

for model_name, configuration in candidate_models.items():

    results = track_model(
        model=configuration["model"],
        model_name=model_name,
        X_test=X_test,
        y_test=y_test,
        threshold=configuration["threshold"],
        artifact_model=configuration.get("artifact_model"),
        additional_params=configuration.get("additional_params"),
    )

    experiment_results[model_name] = results


# ============================================================
# 17. COMPARE ALL CANDIDATE MODELS
# ============================================================

comparison_df = pd.DataFrame.from_dict(
    experiment_results,
    orient="index",
)

comparison_df.index.name = "model"

comparison_df = comparison_df.sort_values(
    by="f1_score",
    ascending=False,
)

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison_df.round(4))

# Save comparison results
comparison_df.to_csv(
    PROJECT_ROOT / "model_comparison.csv"
)


# ============================================================
# 18. SAVE FINAL PRODUCTION MODEL
# ============================================================

final_model_path = MODEL_DIR / "xgb_model3.joblib"

joblib.dump(
    final_model,
    final_model_path,
)

print("\nFINAL MODEL SAVED")
print("Model path:", final_model_path)


# ============================================================
# 19. FINAL MODEL EVALUATION
# ============================================================

final_evaluation = evaluate_model(
    model=ml_pipeline5,
    X_test=X_test,
    y_test=y_test,
    threshold=FINAL_THRESHOLD,
)

print("\nFINAL MODEL METRICS")

for metric, value in final_evaluation["metrics"].items():
    print(f"{metric}: {value:.4f}")

print("\nFinal confusion matrix:")
print(final_evaluation["confusion_matrix"])

print("\nMLflow experiment tracking completed.")
