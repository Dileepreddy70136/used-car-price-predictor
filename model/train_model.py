"""
Complete ML Training Pipeline for Used Car Price Prediction.
Trains Linear Regression, Random Forest, and ANN models,
compares them, and saves the best model along with preprocessing artifacts.
"""

import os
import sys
import json
import warnings
import io

# Fix Windows terminal encoding for Unicode
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

warnings.filterwarnings('ignore')

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODEL_DIR = BASE_DIR
STATIC_DIR = os.path.join(PROJECT_DIR, 'static', 'images', 'plots')

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def load_and_clean_data(csv_path):
    """Load dataset and perform cleaning."""
    print("=" * 60)
    print("STEP 1: Loading and Cleaning Data")
    print("=" * 60)

    df = pd.read_csv(csv_path)
    print(f"Original shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nData types:\n{df.dtypes}")

    # Handle missing values
    for col in ['Engine_CC', 'Power_BHP', 'Mileage_kmpl', 'Seats']:
        if col in df.columns:
            df[col].fillna(df[col].median(), inplace=True)

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    # Remove outliers using IQR for Price
    Q1 = df['Price'].quantile(0.01)
    Q3 = df['Price'].quantile(0.99)
    df = df[(df['Price'] >= Q1) & (df['Price'] <= Q3)]

    print(f"\nCleaned shape: {df.shape}")
    print(f"Missing values after cleaning:\n{df.isnull().sum().sum()}")

    return df


def create_visualizations(df):
    """Generate and save visualizations."""
    print("\n" + "=" * 60)
    print("STEP 2: Creating Visualizations")
    print("=" * 60)

    sns.set_theme(style='darkgrid', palette='husl')
    plt.rcParams.update({'figure.figsize': (10, 6), 'font.size': 12})

    # 1. Price Distribution
    fig, ax = plt.subplots()
    ax.hist(df['Price'] / 100000, bins=50, color='#6366f1', edgecolor='white', alpha=0.8)
    ax.set_xlabel('Price (Lakhs ₹)', fontsize=14)
    ax.set_ylabel('Frequency', fontsize=14)
    ax.set_title('Distribution of Used Car Prices', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'price_distribution.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Price distribution plot saved")

    # 2. Price vs Year
    fig, ax = plt.subplots()
    year_price = df.groupby('Year')['Price'].mean() / 100000
    ax.plot(year_price.index, year_price.values, 'o-', color='#8b5cf6', linewidth=2, markersize=8)
    ax.fill_between(year_price.index, year_price.values, alpha=0.15, color='#8b5cf6')
    ax.set_xlabel('Year', fontsize=14)
    ax.set_ylabel('Avg Price (Lakhs ₹)', fontsize=14)
    ax.set_title('Average Price by Year of Manufacture', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'price_vs_year.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Price vs Year plot saved")

    # 3. Price vs Kilometers Driven
    fig, ax = plt.subplots()
    sample = df.sample(min(1000, len(df)), random_state=42)
    scatter = ax.scatter(sample['Kilometers_Driven'] / 1000, sample['Price'] / 100000,
                         c=sample['Year'], cmap='viridis', alpha=0.6, s=30)
    plt.colorbar(scatter, label='Year')
    ax.set_xlabel('Kilometers Driven (×1000)', fontsize=14)
    ax.set_ylabel('Price (Lakhs ₹)', fontsize=14)
    ax.set_title('Price vs Kilometers Driven', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'price_vs_mileage.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Price vs Mileage plot saved")

    # 4. Brand-wise Average Price
    fig, ax = plt.subplots(figsize=(12, 6))
    brand_price = df.groupby('Brand')['Price'].mean().sort_values(ascending=True) / 100000
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(brand_price)))
    brand_price.plot(kind='barh', ax=ax, color=colors)
    ax.set_xlabel('Average Price (Lakhs ₹)', fontsize=14)
    ax.set_ylabel('Brand', fontsize=14)
    ax.set_title('Average Price by Brand', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'brand_price.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Brand-wise price plot saved")

    # 5. Fuel Type Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fuel_counts = df['Fuel_Type'].value_counts()
    colors_pie = ['#6366f1', '#8b5cf6', '#a78bfa', '#c4b5fd', '#ddd6fe']
    axes[0].pie(fuel_counts.values, labels=fuel_counts.index, autopct='%1.1f%%',
                colors=colors_pie, startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Fuel Type Distribution', fontsize=14, fontweight='bold')

    fuel_price = df.groupby('Fuel_Type')['Price'].mean().sort_values() / 100000
    fuel_price.plot(kind='bar', ax=axes[1], color='#8b5cf6', edgecolor='white')
    axes[1].set_xlabel('Fuel Type', fontsize=12)
    axes[1].set_ylabel('Average Price (Lakhs ₹)', fontsize=12)
    axes[1].set_title('Avg Price by Fuel Type', fontsize=14, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'fuel_analysis.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Fuel analysis plot saved")

    # 6. Transmission Analysis
    fig, ax = plt.subplots()
    trans_price = df.groupby('Transmission')['Price'].mean() / 100000
    trans_price.plot(kind='bar', ax=ax, color=['#6366f1', '#8b5cf6'], edgecolor='white', width=0.5)
    ax.set_xlabel('Transmission', fontsize=14)
    ax.set_ylabel('Average Price (Lakhs ₹)', fontsize=14)
    ax.set_title('Average Price by Transmission Type', fontsize=16, fontweight='bold')
    ax.tick_params(axis='x', rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'transmission_analysis.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Transmission analysis plot saved")

    # 7. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                center=0, ax=ax, square=True, linewidths=1)
    ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'correlation_heatmap.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Correlation heatmap saved")

    # 8. Owner Type Analysis
    fig, ax = plt.subplots()
    owner_price = df.groupby('Owner_Type')['Price'].mean() / 100000
    owner_order = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above']
    owner_price = owner_price.reindex(owner_order)
    owner_price.plot(kind='bar', ax=ax, color=['#22c55e', '#eab308', '#f97316', '#ef4444'],
                     edgecolor='white', width=0.6)
    ax.set_xlabel('Owner Type', fontsize=14)
    ax.set_ylabel('Average Price (Lakhs ₹)', fontsize=14)
    ax.set_title('Price Depreciation by Owner Type', fontsize=16, fontweight='bold')
    ax.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'owner_analysis.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Owner type analysis plot saved")

    # 9. Location-wise Average Price
    fig, ax = plt.subplots(figsize=(14, 6))
    loc_price = df.groupby('Location')['Price'].mean().sort_values(ascending=True) / 100000
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(loc_price)))
    loc_price.plot(kind='barh', ax=ax, color=colors)
    ax.set_xlabel('Average Price (Lakhs ₹)', fontsize=14)
    ax.set_ylabel('Location', fontsize=14)
    ax.set_title('Average Price by Location', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'location_price.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Location-wise price plot saved")

    print(f"\nAll visualizations saved to: {STATIC_DIR}")


def preprocess_features(df):
    """Encode categorical features and scale numerical features."""
    print("\n" + "=" * 60)
    print("STEP 3: Feature Engineering & Preprocessing")
    print("=" * 60)

    # Create car age feature
    df['Car_Age'] = 2025 - df['Year']

    # Encode categorical features
    label_encoders = {}
    categorical_cols = ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner_Type', 'Location']

    for col in categorical_cols:
        le = LabelEncoder()
        df[col + '_Encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"  Encoded {col}: {len(le.classes_)} categories")

    # Select features for model
    feature_cols = [
        'Year', 'Kilometers_Driven', 'Engine_CC', 'Power_BHP',
        'Mileage_kmpl', 'Seats', 'Car_Age',
        'Brand_Encoded', 'Model_Encoded', 'Fuel_Type_Encoded',
        'Transmission_Encoded', 'Owner_Type_Encoded', 'Location_Encoded'
    ]

    X = df[feature_cols].values
    y = df['Price'].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"\n  Feature shape: {X_scaled.shape}")
    print(f"  Target shape: {y.shape}")
    print(f"  Features: {feature_cols}")

    return X_scaled, y, scaler, label_encoders, feature_cols


def train_linear_regression(X_train, X_test, y_train, y_test):
    """Train and evaluate Linear Regression (Ridge + Polynomial) model."""
    print("\n  [1/3] Training Linear Regression (Ridge + Poly)...")
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('ridge', Ridge(alpha=1.0))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    # Clamp negative predictions
    y_pred = np.maximum(y_pred, 50000)

    metrics = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }

    print(f"    MAE: ₹{metrics['MAE']:,.0f}")
    print(f"    RMSE: ₹{metrics['RMSE']:,.0f}")
    print(f"    R² Score: {metrics['R2']:.4f}")

    return model, metrics, y_pred


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train and evaluate Random Forest model with hyperparameter tuning."""
    print("\n  [2/3] Training Random Forest...")

    # Quick grid search
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [15, 25],
        'min_samples_split': [2, 5],
    }

    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='r2',
                               n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    metrics = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }

    print(f"    Best params: {grid_search.best_params_}")
    print(f"    MAE: ₹{metrics['MAE']:,.0f}")
    print(f"    RMSE: ₹{metrics['RMSE']:,.0f}")
    print(f"    R² Score: {metrics['R2']:.4f}")

    return best_model, metrics, y_pred


def train_ann(X_train, X_test, y_train, y_test, feature_count):
    """Train and evaluate ANN model."""
    print("\n  [3/3] Training Artificial Neural Network...")

    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.optimizers import Adam

        # ANN Architecture
        model = Sequential([
            Dense(128, activation='relu', input_shape=(feature_count,)),
            BatchNormalization(),
            Dropout(0.2),

            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),

            Dense(32, activation='relu'),
            BatchNormalization(),

            Dense(1, activation='linear')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

        print(f"\n    Model Summary:")
        model.summary(print_fn=lambda x: print(f"    {x}"))

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]

        history = model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=32,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=1
        )

        y_pred = model.predict(X_test).flatten()

        metrics = {
            'MAE': mean_absolute_error(y_test, y_pred),
            'MSE': mean_squared_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R2': r2_score(y_test, y_pred)
        }

        print(f"\n    MAE: ₹{metrics['MAE']:,.0f}")
        print(f"    RMSE: ₹{metrics['RMSE']:,.0f}")
        print(f"    R² Score: {metrics['R2']:.4f}")

        # Save training history plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(history.history['loss'], label='Training Loss', color='#6366f1')
        axes[0].plot(history.history['val_loss'], label='Validation Loss', color='#ef4444')
        axes[0].set_title('ANN Training Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history.history['mae'], label='Training MAE', color='#6366f1')
        axes[1].plot(history.history['val_mae'], label='Validation MAE', color='#ef4444')
        axes[1].set_title('ANN Training MAE', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(os.path.join(STATIC_DIR, 'ann_training_history.png'), dpi=100, bbox_inches='tight')
        plt.close()

        return model, metrics, y_pred, True

    except ImportError:
        print("    ⚠ TensorFlow not available. Skipping ANN training.")
        return None, None, None, False


def save_model_comparison(metrics_dict):
    """Create and save model comparison visualization."""
    print("\n" + "=" * 60)
    print("STEP 5: Model Comparison")
    print("=" * 60)

    models = list(metrics_dict.keys())
    r2_scores = [metrics_dict[m]['R2'] for m in models]
    mae_scores = [metrics_dict[m]['MAE'] / 100000 for m in models]
    rmse_scores = [metrics_dict[m]['RMSE'] / 100000 for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # R² Score
    colors = ['#6366f1', '#8b5cf6', '#a78bfa']
    bars = axes[0].bar(models, r2_scores, color=colors[:len(models)], edgecolor='white', width=0.5)
    axes[0].set_title('R² Score (Higher is Better)', fontsize=14, fontweight='bold')
    axes[0].set_ylim(0, 1.1)
    for bar, score in zip(bars, r2_scores):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                     f'{score:.4f}', ha='center', fontsize=12, fontweight='bold')

    # MAE
    bars = axes[1].bar(models, mae_scores, color=colors[:len(models)], edgecolor='white', width=0.5)
    axes[1].set_title('MAE in Lakhs ₹ (Lower is Better)', fontsize=14, fontweight='bold')
    for bar, score in zip(bars, mae_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                     f'₹{score:.2f}L', ha='center', fontsize=11, fontweight='bold')

    # RMSE
    bars = axes[2].bar(models, rmse_scores, color=colors[:len(models)], edgecolor='white', width=0.5)
    axes[2].set_title('RMSE in Lakhs ₹ (Lower is Better)', fontsize=14, fontweight='bold')
    for bar, score in zip(bars, rmse_scores):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                     f'₹{score:.2f}L', ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'model_comparison.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Model comparison plot saved")

    for name, metrics in metrics_dict.items():
        print(f"\n  {name}:")
        print(f"    R² = {metrics['R2']:.4f}, MAE = ₹{metrics['MAE']:,.0f}, RMSE = ₹{metrics['RMSE']:,.0f}")


def save_feature_importance(model, feature_cols, model_name):
    """Save feature importance plot for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))
        ax.barh(range(len(indices)), importances[indices], color=colors)
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_cols[i] for i in indices])
        ax.set_xlabel('Feature Importance', fontsize=14)
        ax.set_title(f'Feature Importance ({model_name})', fontsize=16, fontweight='bold')
        plt.tight_layout()
        fig.savefig(os.path.join(STATIC_DIR, 'feature_importance.png'), dpi=100, bbox_inches='tight')
        plt.close()
        print("  ✓ Feature importance plot saved")

        # Return as dictionary
        return {feature_cols[i]: float(importances[i]) for i in indices}
    return {}


def save_prediction_vs_actual(y_test, predictions_dict):
    """Save prediction vs actual scatter plot."""
    n = len(predictions_dict)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    colors = ['#6366f1', '#8b5cf6', '#a78bfa']

    for idx, (name, y_pred) in enumerate(predictions_dict.items()):
        ax = axes[idx]
        ax.scatter(y_test / 100000, y_pred / 100000, alpha=0.3, s=15, color=colors[idx])
        max_val = max(y_test.max(), y_pred.max()) / 100000
        ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Price (Lakhs ₹)', fontsize=12)
        ax.set_ylabel('Predicted Price (Lakhs ₹)', fontsize=12)
        ax.set_title(f'{name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(STATIC_DIR, 'prediction_vs_actual.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✓ Prediction vs Actual plot saved")


def main():
    print("\n" + "🚗" * 30)
    print("  USED CAR PRICE PREDICTION - MODEL TRAINING PIPELINE")
    print("🚗" * 30 + "\n")

    # Check for dataset
    csv_path = os.path.join(DATA_DIR, 'used_cars.csv')
    if not os.path.exists(csv_path):
        print("Dataset not found. Generating synthetic dataset...")
        import subprocess
        gen_script = os.path.join(DATA_DIR, 'generate_dataset.py')
        subprocess.run([sys.executable, gen_script], check=True)
        csv_path = os.path.join(DATA_DIR, 'used_cars.csv')

    # Step 1: Load and clean
    df = load_and_clean_data(csv_path)

    # Step 2: Visualizations
    create_visualizations(df)

    # Step 3: Preprocess
    X, y, scaler, label_encoders, feature_cols = preprocess_features(df)

    # Step 4: Train-Test Split
    print("\n" + "=" * 60)
    print("STEP 4: Training Models")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"  Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    metrics_dict = {}
    predictions_dict = {}

    # Train Linear Regression
    lr_model, lr_metrics, lr_pred = train_linear_regression(X_train, X_test, y_train, y_test)
    metrics_dict['Linear Regression'] = lr_metrics
    predictions_dict['Linear Regression'] = lr_pred

    # Train Random Forest
    rf_model, rf_metrics, rf_pred = train_random_forest(X_train, X_test, y_train, y_test)
    metrics_dict['Random Forest'] = rf_metrics
    predictions_dict['Random Forest'] = rf_pred

    # Train ANN
    ann_model, ann_metrics, ann_pred, ann_available = train_ann(
        X_train, X_test, y_train, y_test, X_train.shape[1]
    )
    if ann_available:
        metrics_dict['ANN'] = ann_metrics
        predictions_dict['ANN'] = ann_pred

    # Step 5: Compare models
    save_model_comparison(metrics_dict)

    # Prediction vs Actual plot
    save_prediction_vs_actual(y_test, predictions_dict)

    # Feature importance from Random Forest
    feature_imp = save_feature_importance(rf_model, feature_cols, 'Random Forest')

    # Step 6: Save best model
    print("\n" + "=" * 60)
    print("STEP 6: Saving Best Model & Artifacts")
    print("=" * 60)

    best_model_name = max(metrics_dict, key=lambda k: metrics_dict[k]['R2'])
    print(f"  Best model: {best_model_name} (R² = {metrics_dict[best_model_name]['R2']:.4f})")

    # Save all models
    joblib.dump(lr_model, os.path.join(MODEL_DIR, 'linear_regression.pkl'))
    joblib.dump(rf_model, os.path.join(MODEL_DIR, 'random_forest.pkl'))
    print("  ✓ Linear Regression model saved")
    print("  ✓ Random Forest model saved")

    if ann_available:
        ann_model.save(os.path.join(MODEL_DIR, 'ann_model.h5'))
        print("  ✓ ANN model saved")

    # Save scaler and encoders
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, 'label_encoders.pkl'))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, 'feature_columns.pkl'))
    print("  ✓ Scaler saved")
    print("  ✓ Label encoders saved")
    print("  ✓ Feature columns saved")

    # Save metadata
    # Build encoders info for the app
    encoders_info = {}
    for col, le in label_encoders.items():
        encoders_info[col] = list(le.classes_)

    metadata = {
        'best_model': best_model_name,
        'metrics': {k: {mk: float(mv) for mk, mv in v.items()} for k, v in metrics_dict.items()},
        'feature_columns': feature_cols,
        'encoders_info': encoders_info,
        'feature_importance': feature_imp,
        'dataset_size': len(df),
        'train_size': int(X_train.shape[0]),
        'test_size': int(X_test.shape[0]),
    }

    with open(os.path.join(MODEL_DIR, 'model_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print("  ✓ Model metadata saved")

    print("\n" + "🎉" * 30)
    print("  TRAINING COMPLETE!")
    print("🎉" * 30)
    print(f"\n  Best Model: {best_model_name}")
    print(f"  R² Score: {metrics_dict[best_model_name]['R2']:.4f}")
    print(f"  MAE: ₹{metrics_dict[best_model_name]['MAE']:,.0f}")
    print(f"\n  All files saved to: {MODEL_DIR}")
    print(f"  Plots saved to: {STATIC_DIR}")


if __name__ == '__main__':
    main()
