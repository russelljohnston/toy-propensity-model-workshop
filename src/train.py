from data import create_mock_customer_data
from evaluate import evaluate_model
from features import build_features
from model import train_random_forest
import pandas as pd


def main() -> None:
    """Run the full toy ML workflow from raw synthetic data to metrics."""
    workshop_stage_label = "demo pipeline"

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    print("Starting toy propensity model pipeline")
    print()

    print("Generating mock customer data")
    df = create_mock_customer_data(n_rows=1000, random_state=42)
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print()

    print("Previewing dataset")
    print(df.head(10))
    print()

    print("Building features")
    X, y = build_features(df)
    print(f"Feature matrix shape: {X.shape[0]} rows x {X.shape[1]} columns")
    print("Target distribution:")
    print(y.value_counts(normalize=True).round(3))
    print()

    print("Training Random Forest model")
    model, X_train, X_test, y_train, y_test = train_random_forest(X, y, random_state=42)
    print("Model training completed")
    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print()

    print("Evaluating model")
    metrics = evaluate_model(model, X_test, y_test)
    print()

    print("Displaying metrics")
    for metric_name, metric_value in metrics.items():
        readable_name = metric_name.replace("_", " ").title()
        print(f"- {readable_name}: {metric_value:.3f}")
    print()

    print("Pipeline complete")


if __name__ == "__main__":
    main()
