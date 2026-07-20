"""Unit tests for src.preprocessing.clean_data.DataCleaner."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.clean_data import DataCleaner


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'gender': ['Male', 'Female'],
        'SeniorCitizen': [0, 1],
        'Partner': ['Yes', 'No'],
        'Dependents': ['No', 'Yes'],
        'tenure': [5, 24],
        'PhoneService': ['Yes', 'No'],
        'MultipleLines': ['No phone service', 'Yes'],
        'InternetService': ['DSL', 'Fiber optic'],
        'OnlineSecurity': ['No', 'Yes'],
        'OnlineBackup': ['Yes', 'No'],
        'DeviceProtection': ['No', 'No'],
        'TechSupport': ['No', 'Yes'],
        'StreamingTV': ['No', 'Yes'],
        'StreamingMovies': ['No', 'No'],
        'Contract': ['Month-to-month', 'Two year'],
        'PaperlessBilling': ['Yes', 'No'],
        'PaymentMethod': ['Electronic check', 'Credit card (automatic)'],
        'MonthlyCharges': [29.85, 56.95],
        'TotalCharges': [29.85, np.nan],
        'Churn': ['Yes', 'No'],
    })


def test_handle_missing_values_fills_total_charges(sample_df):
    cleaner = DataCleaner(sample_df)
    result = cleaner.handle_missing_values()

    assert result['TotalCharges'].isnull().sum() == 0
    assert cleaner.cleaning_report['missing_values'] == 'handled'


def test_convert_data_types_maps_senior_citizen(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.handle_missing_values()
    result = cleaner.convert_data_types()

    assert result['SeniorCitizen'].tolist() == ['No', 'Yes']
    assert pd.api.types.is_numeric_dtype(result['TotalCharges'])


def test_encode_categorical_variables(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.handle_missing_values()
    cleaner.convert_data_types()
    encoded_df, encodings = cleaner.encode_categorical_variables()

    assert encoded_df['gender'].tolist() == [1, 0]
    assert encoded_df['Partner'].tolist() == [1, 0]
    assert encoded_df['MultipleLines'].tolist() == [0, 1]
    assert encoded_df['InternetService'].tolist() == [1, 2]
    assert encoded_df['Contract'].tolist() == [0, 2]
    assert encoded_df['PaymentMethod'].tolist() == [0, 3]
    assert encoded_df['Churn'].tolist() == [1, 0]
    assert encodings['Contract'] == {'Month-to-month': 0, 'One year': 1, 'Two year': 2}


def test_create_features_adds_expected_columns(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.handle_missing_values()
    cleaner.convert_data_types()
    result = cleaner.create_features()

    assert 'tenure_group' in result.columns
    assert 'avg_charges' in result.columns
    assert 'charge_diff' in result.columns
    assert 'total_services' in result.columns
    assert result['total_services'].tolist() == [2, 4]


def test_get_cleaning_report_tracks_shape(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.handle_missing_values()
    report = cleaner.get_cleaning_report()

    assert report['original_shape'] == sample_df.shape
    assert report['rows_removed'] == 0
