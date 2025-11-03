import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Try to load XGBoost
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    print(" XGBoost not installed. Install it with: pip install xgboost")
    XGB_AVAILABLE = False 


# --------------------------
# Step 1: Load and Clean Data
# --------------------------
def load_and_clean(csv_path="H:\InlighnX Global tech All projects\(7) Airbnb Price Prediction\AB_NYC_2019.csv"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}. Place the file in this folder.")

    df = pd.read_csv(csv_path)
    print(" Loaded data shape:", df.shape)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Ensure price is numeric
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"])

    # Remove extreme outliers
    df = df[df["price"] < 1000]

    # Handle missing reviews_per_month
    if "reviews_per_month" in df.columns:
        df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

    # Normalize categories
    for cat_col in ["room_type", "neighbourhood_group"]:
        if cat_col in df.columns:
            df[cat_col] = (
                df[cat_col].astype(str).str.strip().str.replace(" ", "_", regex=False)
            )

    # One-hot encode
    dummy_cols = [c for c in ["neighbourhood_group", "room_type"] if c in df.columns]
    if dummy_cols:
        df = pd.get_dummies(df, columns=dummy_cols, drop_first=True)

    return df

# --------------------------
# Step 2: Prepare Features
# --------------------------
def prepare_features(df):
    base_features = [
        "latitude",
        "longitude",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
    ]
    available_base = [c for c in base_features if c in df.columns]
    dummy_features = [
        c
        for c in df.columns
        if c.startswith("neighbourhood_group_") or c.startswith("room_type_")
    ]

    features = available_base + dummy_features
    if not features:
        raise ValueError("No features found. Check CSV columns.")

    print(" Using features:", features)

    X = df[features].copy().fillna(0)
    y = df["price"].copy()

    return X, y


# --------------------------
# Step 3: Train & Evaluate
# --------------------------
def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # Linear Regression
    lin = LinearRegression()
    lin.fit(X_train, y_train)
    y_pred_lin = lin.predict(X_test)

    lin_r2 = r2_score(y_test, y_pred_lin)
    lin_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lin))
    print(f"Linear Regression -> R2: {lin_r2:.4f}, RMSE: {lin_rmse:.2f}")

    y_pred_xgb = None
    if XGB_AVAILABLE:
        xgb = XGBRegressor(
            n_estimators=200, random_state=42, n_jobs=-1, verbosity=0
        )
        xgb.fit(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)

        xgb_r2 = r2_score(y_test, y_pred_xgb)
        xgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
        print(f"XGBoost -> R2: {xgb_r2:.4f}, RMSE: {xgb_rmse:.2f}")

    return y_test, y_pred_lin, y_pred_xgb


# --------------------------
# Step 4: Plot Results
# --------------------------
def plot_results(df, y_test, y_pred_lin, y_pred_xgb=None):
    # Distribution
    plt.figure(figsize=(9, 4))
    sns.histplot(df["price"], bins=80, kde=True)
    plt.xlim(0, 500)
    plt.title("Price distribution (clipped 0-500)")
    plt.show()

    # Linear Regression Predictions
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_lin, alpha=0.3)
    plt.plot([0, 500], [0, 500], "r--")
    plt.xlim(0, 500)
    plt.ylim(0, 500)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price (Linear)")
    plt.title("Actual vs Predicted (Linear Regression)")
    plt.show()

    # XGBoost Predictions
    if y_pred_xgb is not None:
        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, y_pred_xgb, alpha=0.3, color="orange")
        plt.plot([0, 500], [0, 500], "r--")
        plt.xlim(0, 500)
        plt.ylim(0, 500)
        plt.xlabel("Actual Price")
        plt.ylabel("Predicted Price (XGBoost)")
        plt.title("Actual vs Predicted (XGBoost)")
        plt.show()


# --------------------------
# Step 5: Main
# --------------------------
def main():
    df = load_and_clean("AB_NYC_2019.csv")
    X, y = prepare_features(df)
    y_test, y_pred_lin, y_pred_xgb = train_and_evaluate(X, y)
    plot_results(df, y_test, y_pred_lin, y_pred_xgb)


if __name__ == "__main__":
    main()


