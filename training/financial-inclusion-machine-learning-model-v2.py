## Financial-Inclusion-Machine-Learning-Model


# loading python packages.
import numpy as np
import pandas as pd

# ## Data Loading and inspection


# load the training and testing dataset
train_set = pd.read_csv("../data/train.csv")
test_set = pd.read_csv("../data/test.csv")


train_set["year"] = train_set["year"].astype("str")
test_set["year"] = test_set["year"].astype("str")


categ = train_set.select_dtypes("str")

# select columns for training
cols = [
    "country",
    "year",
    "bank_account",
    "location_type",
    "cellphone_access",
    "gender_of_respondent",
    "relationship_with_head",
    "marital_status",
    "education_level",
    "job_type",
]


# Exploratory data analysis on numerical data `training dataset`


num = train_set.select_dtypes(["int", "float"])  # selects only columns with numerical data

"""
# num_cols = list(num)[1:] # numerical column list
# print("numerical column list: ", num_cols)
"""


num_cols = list(num)

# numerical data - training set
train_set_num = train_set[num_cols]
train_set_num.describe().T  # descriptive statistics of numerical columns


# categorical columns of test data
categ_test = test_set.select_dtypes("str")

cols_test = [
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


# ## Preparing data for model training.
#
# It includes:
# - re-ordering columns.
# - seperating dependent variable from the independent variable in the training dataset.
# - spliting the dataset into training and testing sets.


# filtering and re-ordering the column fields for model building purpose
train_cols = [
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
    "bank_account",
]

test_cols = [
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
# creates new traing and testing data with the required columns.
testing_set1 = test_set[test_cols]
training_set1 = train_set[train_cols]

# Separate training features from target
# creating X_train, y_train and X_test variables

X = training_set1.drop(["bank_account"], axis=1)
y = training_set1["bank_account"]
X_test = testing_set1


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# set label encoder on y variable
le = LabelEncoder()
y = le.fit_transform(y)

# splits the data into training and testing dataset
# with ratio of 70:30
# stratification will be implemented to ensure balanced data distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)


# ## Machine learning pipeline
# The cells below sets up a pipeline to handle missing data, standardize columns and fit a supervised model.


# Using sklearn Pipeline package and transformers.

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# columns list for the training set

categ_cols1 = [
    "country",
    "location_type",
    "cellphone_access",
    "gender_of_respondent",
    "relationship_with_head",
    "marital_status",
    "education_level",
    "job_type",
]

# Define data processing for numeric features
numeric_transformer = Pipeline(
    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
)

# Define data processing for categorical features
categorical_transformer = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)


# Combine transformers into a single preprocessor steps
preprocessor = ColumnTransformer(
    [
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, categ_cols1),
    ]
)

# Chains the preprocessor step with a final model
ml_pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(class_weight="balanced")),
    ]
)

# Fit and predict seamlessly on data frames - MODEL 1
ml_pipeline.fit(X_train, y_train)

predictions1 = ml_pipeline.predict(X_test)
accuracy_score = ml_pipeline.score(X_test, y_test)
f1 = f1_score(y_test, predictions1)

print(classification_report(y_test, predictions1))

print("Logistics regression accuracy score: ", accuracy_score)
print("f1 score: ", f1)

# ### FInding the best classifier by  using `Pipeline and GridSearch`


from sklearn.model_selection import GridSearchCV

#  Create a baseline pipeline with a placeholder estimator
pipeline_01 = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression()),  # Placeholder
    ]
)

#  parameter grid that sets model variables
param_grid = [
    {"classifier": [LogisticRegression()], "classifier__C": [0.1, 1.0, 10.0]},
    {
        "classifier": [RandomForestClassifier(random_state=42)],
        "classifier__n_estimators": [50, 100, 200],
    },
]

#  Grid Search
grid_search = GridSearchCV(pipeline_01, param_grid, cv=5, scoring="f1")
grid_search.fit(X_train, y_train)

# prints results.
print("Best Model & Params:", grid_search.best_params_)
print("Best Score (f1-score):", grid_search.best_score_)

# The best pipeline is already fitted and ready to predict!- MODEL2
best_pipeline = grid_search.best_estimator_
predictions2 = best_pipeline.predict(X_test)

from sklearn.metrics import classification_report

print("logistics regression model  evaluation: ")
print(confusion_matrix(y_test, predictions1))
print(classification_report(y_test, predictions1))
print("\n")
print("logistics regression with Gridsearch & Cross validation: ")
print(confusion_matrix(y_test, predictions2))
print(classification_report(y_test, predictions2))

# ## Feature selection pipeline - `Recursive Feature Selection with Cross-validation`
#
# This pipeline combines three main stages:
# 1. preprocess — transforms your input data.
# 2. select — uses RFECV (Recursive Feature Elimination with Cross-Validation) to select useful features.
# 3. model — trains a final Logistic Regression model using the selected features.
#


# creating mixed pipeline , includes numeric and categorical column transformation
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# preprocessor defined in IN[41] (cell 41)
mixed_pipeline = Pipeline(
    [
        ("preprocess", preprocessor),
        (
            "select",
            RFECV(
                estimator=LogisticRegression(max_iter=5000),
                step=1,
                cv=cv,
                scoring="accuracy",
                min_features_to_select=5,
                n_jobs=-1,
            ),
        ),
        ("model", LogisticRegression(max_iter=3000)),
    ]
)

# logistics regression with RFECV
mixed_pipeline.fit(X_train, y_train)
predictions3 = mixed_pipeline.predict(X_test)

from sklearn.metrics import classification_report, confusion_matrix

print("Logistic regression with Recurcisve Feature Selection & CV")
print(confusion_matrix(y_test, predictions3))
print(classification_report(y_test, predictions3))


# ## Model Evaluation - `f1 score, classification matrix, confusion matrix, ROC Curve`


from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

# model evaluation reports


classification_report1 = classification_report(y_test, predictions1)
classification_report2 = classification_report(y_test, predictions2)
classification_report3 = classification_report(y_test, predictions3)

print(
    "classification report for logistics regression model: ",
    "\n",
    classification_report1,
    "\n",
    "classification report for logistics regression with Gridsearch & Cross validation: ",
    "\n",
    classification_report2,
    "\n",
    "classification report for Logistic regression with Recurcisve Feature Selection & CV: ",
    "\n",
    classification_report3,
    "\n",
)


conf_matrix1 = confusion_matrix(y_test, predictions1)
conf_matrix2 = confusion_matrix(y_test, predictions2)
conf_matrix3 = confusion_matrix(y_test, predictions3)

print(
    "confusion matrix for logistics regression model: ",
    "\n",
    confusion_matrix(y_test, predictions1),
    "\n",
    "confusion matrix for logistics regression with Gridsearch & Cross validation: ",
    "\n",
    confusion_matrix(y_test, predictions2),
    "\n",
    "confusion matrix for Logistic regression with Recurcisve Feature Selection & CV: ",
    "\n",
    confusion_matrix(y_test, predictions3),
    "\n",
)


roc_auc1 = roc_auc_score(y_test, predictions1)
roc_auc2 = roc_auc_score(y_test, predictions2)
roc_auc3 = roc_auc_score(y_test, predictions3)


print(
    "ROC , AUC for logistics regression model:",
    roc_auc_score(y_test, predictions1),
    "\n",
    "ROC , AUC for logistics regression with Gridsearch & Cross validation:",
    roc_auc_score(y_test, predictions2),
    "\n",
    "ROC , AUC forLogistic regression with Recurcisve Feature Selection & CV:",
    roc_auc_score(y_test, predictions3),
    "\n",
)


# ## Testing the performance of ensemble models - `Random Forest and Xgboost models`


# Using sklearn Pipeline package and transformers.
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Chains the preprocessor step with a random-forest
ml_pipeline2 = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
ml_pipeline2.fit(X_train, y_train)
pred2 = ml_pipeline2.predict(X_test)


# Chains the preprocessor step with a xgboost

ml_pipeline3 = Pipeline(
    [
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
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
ml_pipeline3.fit(X_train, y_train)
pred3 = ml_pipeline3.predict(X_test)

print("Random-forest model evaluation")
print(confusion_matrix(y_test, pred2), "\n")
print(classification_report(y_test, pred2))
print("\n ROC , AUC for Random-forest model ", np.round(roc_auc_score(y_test, pred2), 2))
print("---------------------------------------------------------------------------")
print("xgboost model evaluation")
print(confusion_matrix(y_test, pred3), "\n")
print(classification_report(y_test, pred3))
print("\n ROC , AUC for xgboost model ", np.round(roc_auc_score(y_test, pred3), 2))


# ### Tuning the most optimal model
#  scale_pos_weight=0.16
#
#   = count class 1/countclass 0
#   =994/6064
#
#  To penalize the model heavily when it misclassifies Class 0— the  `scale_pos_weight` should set this value to less than 1.
#


# tuning the most optimal model

ml_pipeline4 = Pipeline(
    [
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
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
ml_pipeline4.fit(X_train, y_train)
pred4 = ml_pipeline4.predict(X_test)

# tuned model
print("tuned xgboost model evaluation")
print(confusion_matrix(y_test, pred4), "\n")
print(classification_report(y_test, pred4))
print("\n ROC , AUC for tuned xgboost model", np.round(roc_auc_score(y_test, pred4), 2))

# select best model for the imblamnce data.
import joblib

joblib.dump(best_pipeline, "../models/random_forest_model.joblib")
joblib.dump(ml_pipeline3, "../models/xgb_model2.joblib")

# ## Defining custom threshold based on business logic requirement.


# tuning the most optimal model
ml_pipeline5 = Pipeline(
    [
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
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
ml_pipeline5.fit(X_train, y_train)
pred5 = ml_pipeline5.predict(X_test)

# 1. Get the raw probabilities for Class 1
# [:, 1] extracts the probability of the person HAVING a bank account (Class 1)
y_probs = ml_pipeline5.predict_proba(X_test)[:, 1]

# 2. Set your custom threshold
# To dial back the aggressive tuning, let's lower this from your implied high threshold.
# Try 0.40 first (making it slightly easier to be classified as Class 1, which balances Class 0)
custom_threshold = 0.40

# 3. Generate predictions based on the new threshold
# If probability >= threshold, they get a 1 (Has account). Otherwise, they get a 0 (No account).
y_pred_custom = (y_probs >= custom_threshold).astype(int)


print("prediction probabilities: ", y_probs)
print("predcitction based on threshold: ", y_pred_custom)

# final model, threshold =.4

print("final xgboost model evaluation")
print(confusion_matrix(y_test, y_pred_custom), "\n")
print(classification_report(y_test, y_pred_custom))
print("\n ROC , AUC for final xgboost model ", np.round(roc_auc_score(y_test, y_pred_custom), 2))

import custom_model

print("Module location:", custom_model.__file__)
print("Available names:", dir(custom_model))

import importlib

import custom_model

importlib.reload(custom_model)
print(dir(custom_model))

from custom_model import ThresholdXGBClassifier

print("Import successful!")

import joblib

# Wrap trained pipeline
final_model = ThresholdXGBClassifier(trained_pipeline=ml_pipeline5, threshold=0.40)

# Save model
joblib.dump(final_model, "../models/xgb_model3.joblib")
