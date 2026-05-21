import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "customer_id",
    "age",
    "annual_income",
    "pension_pot_value",
    "has_protection_product",
    "years_as_customer",
    "digital_engagement_score",
    "previous_campaign_responses",
    "number_of_products",
    "advice_flag",
    "target",
}


def add_income_band(df: pd.DataFrame) -> pd.DataFrame:
    """Add a simple income band feature."""
    result = df.copy()
    result["income_band"] = pd.cut(
        result["annual_income"],
        bins=[0, 35000, 65000, 100000, float("inf")],
        labels=["low", "medium", "high", "very_high"],
        include_lowest=True,
    )
    return result


def add_pension_pot_band(df: pd.DataFrame) -> pd.DataFrame:
    """Add a simple pension pot size band feature."""
    result = df.copy()
    result["pension_pot_band"] = pd.cut(
        result["pension_pot_value"],
        bins=[-1, 25000, 100000, 250000, float("inf")],
        labels=["small", "medium", "large", "very_large"],
    )
    return result


def add_engagement_per_product(df: pd.DataFrame) -> pd.DataFrame:
    """Add digital engagement divided by number of products."""
    result = df.copy()
    result["engagement_per_product"] = (
        result["digital_engagement_score"] / result["number_of_products"]
    )
    return result


def add_existing_protection_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add a readable flag for existing protection customers."""
    result = df.copy()
    result["is_existing_protection_customer"] = result["has_protection_product"].astype(int)
    return result


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn raw customer data into model-ready features.

    Keeping feature engineering in a function makes the logic testable and lets
    training, scoring, and notebooks all use the same transformations.
    """
    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    features = add_income_band(df)
    features = add_pension_pot_band(features)
    features = add_engagement_per_product(features)
    features = add_existing_protection_flag(features)

    y = features["target"]

    X = features.drop(columns=["customer_id", "target"])
    X = pd.get_dummies(X, columns=["income_band", "pension_pot_band"], drop_first=False)

    return X, y
