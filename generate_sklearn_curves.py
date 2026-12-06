from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import learning_curve, train_test_split, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent


def load_data() -> pd.DataFrame:
    """Load the Air India dataset from the data/ folder next to this script."""
    data_dir = BASE_DIR / "data"

    if not data_dir.exists():
        raise FileNotFoundError(f"'data' folder not found at: {data_dir}")

    for ext, reader in ((".xlsx", pd.read_excel), (".csv", pd.read_csv)):
        files = sorted(data_dir.glob(f"*{ext}"))
        if files:
            print(f"Loading dataset: {files[0]}")
            return reader(files[0])

    actual_files = [f.name for f in data_dir.iterdir()]
    raise FileNotFoundError(
        f"No .xlsx or .csv found in {data_dir}. Files present: {actual_files}"
    )


def print_eda_summary(df: pd.DataFrame) -> None:
    """Print key statistical findings for Air India flights."""
    economy_avg = df[df["Class"] == "Economy"]["Price"].mean()
    business_avg = df[df["Class"] == "Business"]["Price"].mean()
    late_avg = df[df["Days_Left"] <= 7]["Price"].mean()
    early_avg = df[df["Days_Left"] > 21]["Price"].mean()

    print("=== Air India Dataset Summary ===")
    print(f"Total Records               : {len(df)}")
    print(f"Economy Avg Price           : INR {economy_avg:,.2f}")
    print(f"Business Avg Price          : INR {business_avg:,.2f}")
    print(f"Late Booking Avg (<=7 days) : INR {late_avg:,.2f}")
    print(f"Early Booking Avg (>21 days): INR {early_avg:,.2f}\n")


def build_pipeline() -> Pipeline:
    """Create a scikit-learn preprocessing and Random Forest pipeline."""
    categorical_features = ["Source_City", "Destination_City", "Stops", "Class"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ],
        remainder="passthrough",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=50, random_state=42)),
        ]
    )


def generate_curves(df: pd.DataFrame) -> None:
    """Train model, evaluate performance, and save diagnostic curves."""
    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = [
        "Source_City",
        "Destination_City",
        "Stops",
        "Class",
        "Duration",
        "Days_Left",
    ]
    X = df[feature_cols]
    y = df["Price"]

    model = build_pipeline()

    # Train/Test Split Evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100

    print("=== Random Forest Model Performance (20% Test Set) ===")
    print(f"R-squared (R2) : {r2:.4f}")
    print(f"MAE            : INR {mae:,.2f}")
    print(f"MAPE           : {mape:.2f}%\n")

    # Plot 1: Learning Curve, Plot 2: Validation Curve, Plot 3: Actual vs. Predicted
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Learning Curve
    train_sizes, train_scores, test_scores = learning_curve(
        model,
        X,
        y,
        cv=5,
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5),
        scoring="r2",
    )
    axes[0].plot(
        train_sizes,
        np.mean(train_scores, axis=1),
        "o-",
        color="red",
        label="Training Score (R²)",
    )
    axes[0].plot(
        train_sizes,
        np.mean(test_scores, axis=1),
        "o-",
        color="green",
        label="Cross-Validation Score (R²)",
    )
    axes[0].set_title("1. Learning Curve (Predictive Capacity)")
    axes[0].set_xlabel("Number of Training Examples (Flights)")
    axes[0].set_ylabel("Model Accuracy (R²)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True)

    # 2. Validation Curve
    param_range = [2, 5, 10, 15, 20]
    val_train_scores, val_test_scores = validation_curve(
        model,
        X,
        y,
        param_name="regressor__max_depth",
        param_range=param_range,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    axes[1].plot(
        param_range,
        np.mean(val_train_scores, axis=1),
        "o-",
        color="darkorange",
        label="Training Score",
    )
    axes[1].plot(
        param_range,
        np.mean(val_test_scores, axis=1),
        "o-",
        color="navy",
        label="Cross-Validation Score",
    )
    axes[1].set_title("2. Validation Curve (Hyperparameter Tuning)")
    axes[1].set_xlabel("Max Depth of Decision Trees")
    axes[1].set_ylabel("Model Accuracy (R²)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True)

    # 3. Actual vs. Predicted Airfare
    axes[2].scatter(y_test, y_pred, alpha=0.5, color="blue", edgecolor="k")
    axes[2].plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2)
    axes[2].set_title("3. Actual vs. Predicted Airfare")
    axes[2].set_xlabel("Actual Price (INR)")
    axes[2].set_ylabel("Predicted Price (INR)")
    axes[2].grid(True)

    plt.tight_layout()
    output_path = output_dir / "sklearn_diagnostic_curves.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved diagnostic curves to {output_path}")


if __name__ == "__main__":
    df = load_data()
    print_eda_summary(df)
    generate_curves(df)
