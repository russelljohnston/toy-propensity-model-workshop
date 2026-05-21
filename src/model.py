from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def train_random_forest(X, y, random_state: int = 42):
    """Split the data and train a simple Random Forest classifier."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=random_state,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test
