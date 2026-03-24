import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

def train_modern_model():
    print("🚀 Starting Training Pipeline for Modern Car Price Prediction")
    
    # ─── Load Data ───────────────────────────────────────────
    data_path = 'data/used_cars.csv'
    if not os.path.exists(data_path):
        print(f"✗ Data not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    print(f"✓ Loaded {len(df)} records")

    # ─── Preprocessing ────────────────────────────────────────
    # Fill missing values
    df['Engine_CC'] = df['Engine_CC'].fillna(df['Engine_CC'].median())
    df['Power_BHP'] = df['Power_BHP'].fillna(df['Power_BHP'].median())
    df['Seats'] = df['Seats'].fillna(5)
    
    # Synthesize Condition Score if missing (since it's a vision-based app)
    # In a real scenario, we'd have this in the dataset.
    if 'Condition_Score' not in df.columns:
        print("ℹ Synthesizing Condition_Score for training...")
        # Randomly assign 0.2, 0.5, 1.0 (Bad, Average, Good)
        df['Condition_Score'] = np.random.choice([0.2, 0.5, 1.0], size=len(df), p=[0.2, 0.5, 0.3])

    # ─── Feature Engineering ──────────────────────────────────
    categorical_cols = ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner_Type']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Features: Year, Kilometers_Driven, Condition_Score, Brand, Model, Fuel_Type, Transmission, Owner_Type
    features = ['Year', 'Kilometers_Driven', 'Condition_Score', 'Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner_Type']
    X = df[features]
    y = df['Price']

    # ─── Train/Test Split ─────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ─── Scaling ─────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ─── Model Training ───────────────────────────────────────
    print("🌲 Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42)
    model.fit(X_train_scaled, y_train)

    # ─── Evaluation ──────────────────────────────────────────
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"📊 Model Performance:")
    print(f"   - R² Score: {r2:.4f}")
    print(f"   - MAE: ₹{mae:,.0f}")

    # ─── Save Artifacts ──────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    artifacts = {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_columns': features,
        'metrics': {'r2': r2, 'mae': mae}
    }
    
    save_path = 'models/model_artifacts.pkl'
    joblib.dump(artifacts, save_path)
    print(f"✅ All artifacts saved to {save_path}")

if __name__ == '__main__':
    train_modern_model()
