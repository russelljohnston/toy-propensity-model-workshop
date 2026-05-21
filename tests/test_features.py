import pytest

from data import create_mock_customer_data
from features import (
    add_engagement_per_product,
    add_existing_protection_flag,
    add_income_band,
    add_pension_pot_band,
    build_features,
)


def test_add_income_band_creates_expected_bands_without_mutating_input():
    # Arrange: make a tiny, controlled dataset so the expected bands are obvious.
    # Small inputs make unit tests easier to read than full mock training data.
    df = create_mock_customer_data(n_rows=4, random_state=123)
    df["annual_income"] = [25_000, 50_000, 80_000, 120_000]

    # Act: run only the income band helper, not the whole feature pipeline.
    result = add_income_band(df)

    # Assert: check the new feature contains the exact bands we expect.
    assert list(result["income_band"].astype(str)) == [
        "low",
        "medium",
        "high",
        "very_high",
    ]

    # Assert: helper functions should return a new DataFrame and leave the
    # input unchanged. This avoids confusing side effects in notebooks.
    assert "income_band" not in df.columns


def test_add_pension_pot_band_creates_expected_bands_without_mutating_input():
    # Arrange: use hand-picked pension pot values that each fall into one band.
    # Controlled examples make it clear which rule the test is checking.
    df = create_mock_customer_data(n_rows=4, random_state=123)
    df["pension_pot_value"] = [10_000, 50_000, 150_000, 400_000]

    # Act: run only the pension pot band helper.
    result = add_pension_pot_band(df)

    # Assert: the helper creates the expected labels for each example row.
    assert list(result["pension_pot_band"].astype(str)) == [
        "small",
        "medium",
        "large",
        "very_large",
    ]

    # Assert: the original DataFrame should not be changed in place.
    # This makes each function safer to reuse in a notebook or script.
    assert "pension_pot_band" not in df.columns


def test_add_engagement_per_product_calculates_ratio():
    # Arrange: choose numbers where the ratio is easy to calculate by eye.
    # Unit tests work best when the expected answer is simple and explicit.
    df = create_mock_customer_data(n_rows=3, random_state=123)
    df["digital_engagement_score"] = [20, 60, 90]
    df["number_of_products"] = [1, 3, 2]

    # Act: create the engineered engagement feature.
    result = add_engagement_per_product(df)

    # Assert: engagement per product is score divided by product count.
    assert list(result["engagement_per_product"]) == [20, 20, 45]

    # Assert: the helper should not add columns to the original input DataFrame.
    assert "engagement_per_product" not in df.columns


def test_add_existing_protection_flag_copies_protection_status():
    # Arrange: set the source protection flag directly so expected output is clear.
    df = create_mock_customer_data(n_rows=3, random_state=123)
    df["has_protection_product"] = [0, 1, 1]

    # Act: create the readable model feature from the original source column.
    result = add_existing_protection_flag(df)

    # Assert: the engineered flag should match the source values.
    assert list(result["is_existing_protection_customer"]) == [0, 1, 1]

    # Assert: avoiding mutation means the helper is predictable when called
    # from different notebook cells or from the full build_features function.
    assert "is_existing_protection_customer" not in df.columns


def test_build_features_returns_model_ready_data():
    # Arrange: use generated fake customer data for an end-to-end feature test.
    df = create_mock_customer_data(n_rows=50, random_state=123)

    # Act: build the full feature matrix X and target vector y.
    X, y = build_features(df)

    # Assert: supervised models expect one target value for each feature row.
    assert len(X) == len(y)

    # Assert: the target must not be included in X, otherwise the model could
    # learn the answer directly instead of learning from customer features.
    assert "target" not in X.columns

    # Assert: check that engineered and one-hot encoded features are present.
    assert "engagement_per_product" in X.columns
    assert "income_band_medium" in X.columns


def test_build_features_does_not_leak_target_into_features():
    # Arrange: create normal fake customer data with a target column.
    df = create_mock_customer_data(n_rows=50, random_state=123)

    # Act: build features and ignore y because this test focuses only on X.
    X, _ = build_features(df)

    # Assert: keeping target out of X prevents data leakage. Leakage can make
    # model metrics look excellent in testing but fail on real campaign data.
    assert "target" not in X.columns


def test_build_features_raises_error_for_missing_required_columns():
    # Arrange: remove one required source column to mimic a broken input dataset.
    df = create_mock_customer_data(n_rows=10, random_state=123)
    df = df.drop(columns=["annual_income"])

    # Act and assert: pytest.raises checks that the function fails clearly.
    # A clear ValueError is better than a confusing pandas error later on.
    with pytest.raises(ValueError, match="Missing required columns"):
        build_features(df)
