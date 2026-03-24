"""
train_price_model.py — Train Random Forest for Price Prediction
================================================================
Training Pipeline:
1. Load and clean CarDekho-style dataset
2. Feature engineering (encoding + scaling)
3. Train Random Forest Regressor with hyperparameter tuning
4. Evaluate: MAE, RMSE, R2 Score
5. Generate evaluation plots
6. Save model + artifacts

The model combines:
- Year, KMs Driven (numerical)
- Fuel Type, Transmission, Owner (categorical, encoded)
- Condition Score (from CNN image analysis)
→ Predicts: Selling Price in INR
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─── Add parent directory to path for config import ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CAR_DATA_CSV, PRICE_MODEL_PATH, METADATA_PATH, EVAL_DIR,
    TARGET_COLUMN, TEST_SIZE, RF_N_ESTIMATORS, RF_MAX_DEPTH,
    RF_MIN_SAMPLES_SPLIT, RF_RANDOM_STATE, NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)
from utils.feature_engineer import FeatureEngineer


def load_and_clean_data():
    """
    Load the car dataset and perform data cleaning.
    
    Cleaning steps:
    1. Drop rows with missing target values
    2. Fill missing numerical features with median
    3. Remove price outliers (below 1st and above 99th percentile)
    4. Remove duplicate rows
    
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    print("=" * 60)
    print("  STEP 1: Loading & Cleaning Data")
    print("=" * 60)
    
    # ─── Load CSV ────────────────────────────────────────────────
    df = pd.read_csv(CAR_DATA_CSV)
    print(f"  Original shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    
    # ─── Drop rows where target is missing ───────────────────────
    df = df.dropna(subset=[TARGET_COLUMN])
    
    # ─── Fill missing numerical values with median ───────────────
    for col in NUMERICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled {col} missing values with median: {median_val:.2f}")
    
    # ─── Remove price outliers ───────────────────────────────────
    q_low = df[TARGET_COLUMN].quantile(0.01)
    q_high = df[TARGET_COLUMN].quantile(0.99)
    before = len(df)
    df = df[(df[TARGET_COLUMN] >= q_low) & (df[TARGET_COLUMN] <= q_high)]
    print(f"  Removed {before - len(df)} outlier rows")
    
    # ─── Remove duplicates ───────────────────────────────────────
    df.drop_duplicates(inplace=True)
    
    print(f"  Cleaned shape: {df.shape}")
    print(f"  Price range: Rs.{df[TARGET_COLUMN].min():,.0f} - Rs.{df[TARGET_COLUMN].max():,.0f}")
    
    return df


def generate_eda_plots(df):
    """
    Generate Exploratory Data Analysis plots.
    
    Creates:
    1. Selling price distribution
    2. Price vs Year scatter
    3. Price by fuel type
    4. Price by condition score
    5. Feature correlation heatmap
    6. KMs driven distribution
    
    Args:
        df: Cleaned DataFrame
    """
    print("\n" + "=" * 60)
    print("  STEP 2: Generating EDA Visualizations")
    print("=" * 60)
    
    sns.set_theme(style="darkgrid", palette="husl")
    
    # ─── 1. Price Distribution ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df[TARGET_COLUMN] / 100000, bins=50, color="#6366f1",
            edgecolor="white", alpha=0.85)
    ax.set_xlabel("Selling Price (Lakhs Rs.)", fontsize=13)
    ax.set_ylabel("Frequency", fontsize=13)
    ax.set_title("Distribution of Used Car Selling Prices", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "price_distribution.png"), dpi=100)
    plt.close()
    print("  [OK] Price distribution plot")
    
    # ─── 2. Price vs Year ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    year_price = df.groupby("year")[TARGET_COLUMN].mean() / 100000
    ax.plot(year_price.index, year_price.values, "o-", color="#8b5cf6",
            linewidth=2, markersize=8)
    ax.fill_between(year_price.index, year_price.values, alpha=0.15, color="#8b5cf6")
    ax.set_xlabel("Year of Manufacture", fontsize=13)
    ax.set_ylabel("Average Price (Lakhs Rs.)", fontsize=13)
    ax.set_title("Average Selling Price by Year", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "price_vs_year.png"), dpi=100)
    plt.close()
    print("  [OK] Price vs Year plot")
    
    # ─── 3. Price by Fuel Type ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    fuel_price = df.groupby("fuel_type")[TARGET_COLUMN].mean().sort_values() / 100000
    colors = ["#6366f1", "#8b5cf6", "#a78bfa", "#c4b5fd"][:len(fuel_price)]
    fuel_price.plot(kind="bar", ax=ax, color=colors, edgecolor="white", width=0.6)
    ax.set_xlabel("Fuel Type", fontsize=13)
    ax.set_ylabel("Average Price (Lakhs Rs.)", fontsize=13)
    ax.set_title("Average Price by Fuel Type", fontsize=15, fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "price_by_fuel.png"), dpi=100)
    plt.close()
    print("  [OK] Price by Fuel Type plot")
    
    # ─── 4. Price vs Condition Score ─────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    sample = df.sample(min(1000, len(df)), random_state=42)
    scatter = ax.scatter(
        sample["condition_score"], sample[TARGET_COLUMN] / 100000,
        c=sample["year"], cmap="viridis", alpha=0.6, s=30
    )
    plt.colorbar(scatter, label="Year")
    ax.set_xlabel("Condition Score (from Image CNN)", fontsize=13)
    ax.set_ylabel("Selling Price (Lakhs Rs.)", fontsize=13)
    ax.set_title("Price vs Condition Score", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "price_vs_condition.png"), dpi=100)
    plt.close()
    print("  [OK] Price vs Condition Score plot")
    
    # ─── 5. Correlation Heatmap ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, ax=ax, square=True, linewidths=1)
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "correlation_heatmap.png"), dpi=100)
    plt.close()
    print("  [OK] Correlation heatmap")
    
    # ─── 6. Condition Score Distribution ─────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["condition_score"], bins=40, color="#22c55e",
            edgecolor="white", alpha=0.85)
    ax.set_xlabel("Condition Score", fontsize=13)
    ax.set_ylabel("Frequency", fontsize=13)
    ax.set_title("Distribution of Car Condition Scores", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "condition_distribution.png"), dpi=100)
    plt.close()
    print("  [OK] Condition score distribution plot")
    
    print(f"\n  All plots saved to: {EVAL_DIR}")


def train_random_forest(df):
    """
    Train Random Forest Regressor with hyperparameter tuning.
    
    Pipeline:
    1. Feature engineering (encode + scale)
    2. Train/test split (80/20)
    3. GridSearchCV for best hyperparameters
    4. Train final model
    5. Evaluate on test set
    
    Args:
        df: Cleaned DataFrame
        
    Returns:
        tuple: (model, metrics, feature_engineer, y_test, y_pred)
    """
    print("\n" + "=" * 60)
    print("  STEP 3: Training Random Forest Regressor")
    print("=" * 60)
    
    # ─── Feature engineering ─────────────────────────────────────
    fe = FeatureEngineer()
    X = fe.fit_transform(df)
    y = df[TARGET_COLUMN].values
    
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target shape: {y.shape}")
    print(f"  Features: {fe.get_feature_names()}")
    
    # ─── Train/Test split ────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RF_RANDOM_STATE
    )
    print(f"\n  Train size: {X_train.shape[0]}")
    print(f"  Test size: {X_test.shape[0]}")
    
    # ─── Hyperparameter tuning with GridSearchCV ─────────────────
    print("\n  Running GridSearchCV for best hyperparameters...")
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [15, 20, 25],
        "min_samples_split": [2, 5],
    }
    
    rf = RandomForestRegressor(random_state=RF_RANDOM_STATE, n_jobs=-1)
    grid_search = GridSearchCV(
        rf, param_grid, cv=3, scoring="r2",
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)
    
    # ─── Best model ──────────────────────────────────────────────
    best_model = grid_search.best_estimator_
    print(f"  Best parameters: {grid_search.best_params_}")
    print(f"  Best CV R2: {grid_search.best_score_:.4f}")
    
    # ─── Predict on test set ─────────────────────────────────────
    y_pred = best_model.predict(X_test)
    
    # ─── Calculate evaluation metrics ────────────────────────────
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2)
    }
    
    # ─── Print metrics ───────────────────────────────────────────
    print("\n  " + "-" * 45)
    print("  EVALUATION METRICS (Random Forest)")
    print("  " + "-" * 45)
    print(f"  MAE  : Rs.{mae:,.0f}")
    print(f"  RMSE : Rs.{rmse:,.0f}")
    print(f"  R2   : {r2:.4f} ({r2*100:.1f}%)")
    print("  " + "-" * 45)
    
    return best_model, metrics, fe, y_test, y_pred


def generate_evaluation_plots(y_test, y_pred, metrics, feature_names, 
                                feature_importances):
    """
    Generate model evaluation plots.
    
    Creates:
    1. Predicted vs Actual scatter plot
    2. Residual distribution
    3. Feature importance bar chart
    4. Metrics summary card
    
    Args:
        y_test: Actual test values
        y_pred: Predicted values
        metrics: Dict of evaluation metrics
        feature_names: List of feature names
        feature_importances: Array of feature importance scores
    """
    print("\n" + "=" * 60)
    print("  STEP 4: Generating Evaluation Plots")
    print("=" * 60)
    
    # ─── 1. Predicted vs Actual ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_test / 100000, y_pred / 100000, alpha=0.3, s=15, color="#6366f1")
    max_val = max(y_test.max(), y_pred.max()) / 100000
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")
    ax.set_xlabel("Actual Price (Lakhs Rs.)", fontsize=13)
    ax.set_ylabel("Predicted Price (Lakhs Rs.)", fontsize=13)
    ax.set_title(f"Predicted vs Actual Price (R2 = {metrics['R2']:.4f})",
                 fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "predicted_vs_actual.png"), dpi=100)
    plt.close()
    print("  [OK] Predicted vs Actual plot")
    
    # ─── 2. Residual Distribution ────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    residuals = (y_test - y_pred) / 100000
    ax.hist(residuals, bins=50, color="#8b5cf6", edgecolor="white", alpha=0.85)
    ax.axvline(x=0, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Residual (Lakhs Rs.)", fontsize=13)
    ax.set_ylabel("Frequency", fontsize=13)
    ax.set_title("Residual Distribution", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "residual_distribution.png"), dpi=100)
    plt.close()
    print("  [OK] Residual distribution plot")
    
    # ─── 3. Feature Importance ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    indices = np.argsort(feature_importances)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))
    ax.barh(range(len(indices)), feature_importances[indices], color=colors)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Importance Score", fontsize=13)
    ax.set_title("Feature Importance (Random Forest)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "feature_importance.png"), dpi=100)
    plt.close()
    print("  [OK] Feature importance plot")
    
    # ─── 4. Metrics Summary ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    metric_names = ["MAE", "RMSE", "R2 Score"]
    metric_values = [
        f"Rs.{metrics['MAE']:,.0f}",
        f"Rs.{metrics['RMSE']:,.0f}",
        f"{metrics['R2']:.4f} ({metrics['R2']*100:.1f}%)"
    ]
    
    table = ax.table(
        cellText=[[n, v] for n, v in zip(metric_names, metric_values)],
        colLabels=["Metric", "Value"],
        cellLoc="center",
        loc="center",
        colColours=["#6366f1", "#6366f1"]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1.2, 1.8)
    
    # Style header
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("#e5e7eb")
    
    ax.set_title("Model Evaluation Summary", fontsize=15, fontweight="bold", pad=20)
    plt.tight_layout()
    fig.savefig(os.path.join(EVAL_DIR, "metrics_summary.png"), dpi=100, bbox_inches="tight")
    plt.close()
    print("  [OK] Metrics summary")
    
    print(f"\n  All evaluation plots saved to: {EVAL_DIR}")


def save_artifacts(model, fe, metrics, best_params):
    """
    Save all trained model artifacts to disk.
    
    Saves:
    - Random Forest model (price_model.pkl)
    - Feature engineering artifacts (scaler.pkl, label_encoders.pkl)
    - Model metadata (model_metadata.json)
    
    Args:
        model: Trained RandomForestRegressor
        fe: Fitted FeatureEngineer
        metrics: Dict of evaluation metrics
        best_params: Dict of best hyperparameters
    """
    print("\n" + "=" * 60)
    print("  STEP 5: Saving Models & Artifacts")
    print("=" * 60)
    
    # ─── Save Random Forest model ────────────────────────────────
    joblib.dump(model, PRICE_MODEL_PATH)
    print(f"  [OK] Price model saved to: {PRICE_MODEL_PATH}")
    
    # ─── Save feature engineering artifacts ──────────────────────
    fe.save()
    
    # ─── Save metadata ───────────────────────────────────────────
    metadata = {
        "model_type": "Random Forest Regressor",
        "best_params": best_params,
        "rf_r2": metrics["R2"],
        "rf_mae": metrics["MAE"],
        "rf_rmse": metrics["RMSE"],
        "features": fe.get_feature_names(),
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  [OK] Metadata saved to: {METADATA_PATH}")


def main():
    """Main training pipeline for Random Forest price model."""
    print("\n" + "*" * 60)
    print("  RANDOM FOREST PRICE PREDICTION — TRAINING PIPELINE")
    print("*" * 60)
    
    # ─── Check dataset exists ────────────────────────────────────
    if not os.path.exists(CAR_DATA_CSV):
        print(f"\n  Dataset not found at: {CAR_DATA_CSV}")
        print("  Run: python data/generate_car_data.py first")
        sys.exit(1)
    
    # ─── Step 1: Load and clean ──────────────────────────────────
    df = load_and_clean_data()
    
    # ─── Step 2: EDA Plots ───────────────────────────────────────
    generate_eda_plots(df)
    
    # ─── Step 3: Train Random Forest ─────────────────────────────
    model, metrics, fe, y_test, y_pred = train_random_forest(df)
    
    # ─── Step 4: Evaluation plots ────────────────────────────────
    feature_names = fe.get_feature_names()
    generate_evaluation_plots(
        y_test, y_pred, metrics,
        feature_names, model.feature_importances_
    )
    
    # ─── Step 5: Save everything ─────────────────────────────────
    save_artifacts(model, fe, metrics, model.best_params_ 
                   if hasattr(model, 'best_params_') else {})
    
    # ─── Final summary ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print(f"  R2 Score: {metrics['R2']:.4f} ({metrics['R2']*100:.1f}%)")
    print(f"  MAE: Rs.{metrics['MAE']:,.0f}")
    print(f"  RMSE: Rs.{metrics['RMSE']:,.0f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
