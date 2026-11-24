
"""Data quality tests for the financial inclusion datasets."""

from pathlib import Path

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = BASE_DIR / "data" / "Train.csv"
TEST_PATH = BASE_DIR / "data" / "Test.csv"

REQUIRED_COLUMNS = [
    "country",
    "year",
    "uniqueid",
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

VALID_COUNTRIES = {"Kenya", "Rwanda", "Tanzania", "Uganda"}
VALID_YEARS = {"2016", "2017", "2018"}
VALID_BINARY_VALUES = {"Yes", "No"}


@pytest.fixture(scope="module")
def train_data():
    assert TRAIN_PATH.exists(), f"Training dataset not found: {TRAIN_PATH}"
    return pd.read_csv(TRAIN_PATH)


@pytest.fixture(scope="module")
def test_data():
    assert TEST_PATH.exists(), f"Test dataset not found: {TEST_PATH}"
    return pd.read_csv(TEST_PATH)


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_required_columns_exist(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    missing_columns = set(REQUIRED_COLUMNS) - set(dataset.columns)

    assert not missing_columns, (
        f"{dataset_name} dataset is missing columns: {missing_columns}"
    )


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_no_missing_values(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    missing_values = dataset.isnull().sum()
    missing_values = missing_values[missing_values > 0]

    assert missing_values.empty, (
        f"{dataset_name} dataset contains missing values:\n{missing_values}"
    )


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_no_duplicate_rows(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    assert not dataset.duplicated().any(), (
        f"{dataset_name} dataset contains duplicate rows"
    )


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_valid_countries(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    assert set(dataset["country"].dropna().unique()).issubset(
        VALID_COUNTRIES
    )


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_valid_years(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    assert dataset["year"].notna().all()

    years = dataset["year"].astype(str)

    assert set(years.unique()).issubset(VALID_YEARS)


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_positive_household_size(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    assert (dataset["household_size"] > 0).all()


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_valid_respondent_age(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    assert dataset["age_of_respondent"].between(0, 120).all()


@pytest.mark.parametrize("dataset_name", ["train", "test"])
def test_valid_cellphone_access(dataset_name, train_data, test_data):
    dataset = train_data if dataset_name == "train" else test_data

    assert set(dataset["cellphone_access"].dropna().unique()).issubset(
        VALID_BINARY_VALUES
    )


def test_training_target_exists(train_data):
    assert "bank_account" in train_data.columns


def test_valid_training_target(train_data):
    assert set(train_data["bank_account"].dropna().unique()).issubset(
        {"Yes", "No"}
    )


def test_test_dataset_has_no_target(test_data):
    assert "bank_account" not in test_data.columns
