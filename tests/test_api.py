
"""API quality tests for the financial inclusion ML application."""

import pytest
from fastapi.testclient import TestClient

# directory.app (api.backend) is the FastAPI application module
from api.backend import app


@pytest.fixture(scope="module")
def client():
    """Create a test client for the FastAPI application."""
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture
def valid_payload():
    """Provide valid input for the prediction endpoint."""

    return {
        "country": "Rwanda",
        "year": "2016",
        "location_type": "Rural",
        "cellphone_access": "Yes",
        "household_size": 5,
        "age_of_respondent": 30,
        "gender_of_respondent": "Female",
        "relationship_with_head": "Head of Household",
        "marital_status": "Married/Living together",
        "education_level": "Secondary education",
        "job_type": "Self employed",
    }


def test_api_health(client):
    """Verify that the API is running."""

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "ML Prediction API is running"


def test_prediction_endpoint(client, valid_payload):
    """Verify that the prediction endpoint accepts valid input."""

    response = client.post("/predict", json=valid_payload)

    print("Response status:", response.status_code)
    print("Response details:", response.json())

    assert response.status_code == 200, response.text


def test_prediction_response_structure(client, valid_payload):
    """Verify that the API returns the expected response fields."""

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert "prediction_label" in result
    assert "probabilities" in result
    assert "classification_threshold" in result

    assert result["prediction"] in [0, 1]
    assert result["classification_threshold"] == pytest.approx(0.40)


def test_prediction_probabilities(client, valid_payload):
    """Ensure API prediction probabilities are valid."""

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200

    probabilities = response.json()["probabilities"]

    assert 0 <= probabilities["has_bank_account"] <= 1
    assert 0 <= probabilities["no_bank_account"] <= 1

    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_missing_required_field(client, valid_payload):
    """Ensure missing required fields are rejected."""

    invalid_payload = valid_payload.copy()
    invalid_payload.pop("country")

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_invalid_input_type(client, valid_payload):
    """Ensure invalid input types are rejected."""

    invalid_payload = valid_payload.copy()
    invalid_payload["household_size"] = "not-a-number"

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_unexpected_input_field(client, valid_payload):
    """Ensure unexpected input fields are rejected."""

    invalid_payload = valid_payload.copy()
    invalid_payload["unexpected_field"] = "invalid"

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422
