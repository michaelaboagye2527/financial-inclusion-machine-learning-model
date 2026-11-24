
"""Tests for the financial inclusion XGBoost model."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

# Project root
BASE_DIR = Path(__file__).resolve().parents[1]

# Make the custom model class available during joblib deserialization
sys.path.insert(0, str(BASE_DIR / "training"))

from custom_model import ThresholdXGBClassifier  # noqa: E402

MODEL_PATH = BASE_DIR / "models" / "xgb_model3.joblib"


@pytest.fixture(scope="module")
def model():
    """Load the trained financial inclusion model."""

    assert MODEL_PATH.exists(), f"Model not found: {MODEL_PATH}"

    loaded_model = joblib.load(MODEL_PATH)

    assert isinstance(loaded_model, ThresholdXGBClassifier)

    return loaded_model


@pytest.fixture
def sample_input():
    """Provide a valid sample for model prediction."""

    return pd.DataFrame(
        [
            {
                "country": "Rwanda",
                "year": "2016",
                "location_type": "Rural",
                "cellphone_access": "Yes",
                "household_size": 5,
                "age_of_respondent": 30,
                "gender_of_respondent": "Female",
                "relationship_with_head": "Head of Household",
                "marital_status": "Married-Living together",
                "education_level": "Secondary",
                "job_type": "Self employed",
            }
        ]
    )


def test_model_loads_successfully(model):
    """Verify that the saved model loads correctly."""

    assert model is not None


def test_model_threshold(model):
    """Verify that the classification threshold is 0.40."""

    assert model.threshold == pytest.approx(0.40)


def test_model_predicts_binary_output(model, sample_input):
    """Ensure predictions are either 0 or 1."""

    predictions = model.predict(sample_input)

    assert len(predictions) == len(sample_input)
    assert set(predictions).issubset({0, 1})


def test_prediction_probabilities(model, sample_input):
    """Ensure predicted probabilities are between 0 and 1."""

    probabilities = model.predict_proba(sample_input)

    assert probabilities.shape == (len(sample_input), 2)

    positive_probabilities = probabilities[:, 1]

    assert np.all(positive_probabilities >= 0)
    assert np.all(positive_probabilities <= 1)


def test_classification_threshold_is_applied(model, sample_input):
    """Verify that the custom 0.40 threshold determines predictions."""

    probabilities = model.predict_proba(sample_input)[:, 1]

    expected_predictions = (
        probabilities >= model.threshold
    ).astype(int)

    actual_predictions = model.predict(sample_input)

    np.testing.assert_array_equal(
        actual_predictions,
        expected_predictions,
    )
