"""
feature_engineer.py — Feature Engineering for Price Prediction
===============================================================
Handles encoding, scaling, and transformation of car features
for the Random Forest price prediction model.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ─── Add parent directory to path for config import ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COLUMN,
    SCALER_PATH, LABEL_ENCODERS_PATH
)


class FeatureEngineer:
    """
    Feature engineering pipeline for car price prediction.
    
    Handles:
    - Label encoding of categorical features (fuel_type, transmission, owner)
    - Standard scaling of numerical features (year, kms_driven, condition_score)
    - Feature matrix construction
    - Saving and loading fitted transformers
    """
    
    def __init__(self):
        """Initialize encoders and scaler."""
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, df):
        """
        Fit all transformers on the training data.
        
        Args:
            df: pandas DataFrame with training data
            
        Returns:
            self: For method chaining
        """
        # ─── Fit label encoders for each categorical feature ────
        for col in CATEGORICAL_FEATURES:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.label_encoders[col] = le
        
        # ─── Build feature matrix for scaler fitting ────────────
        feature_matrix = self._build_raw_features(df)
        self.scaler.fit(feature_matrix)
        
        self.is_fitted = True
        return self
    
    def transform(self, df):
        """
        Transform features using fitted encoders and scaler.
        
        Args:
            df: pandas DataFrame to transform
            
        Returns:
            np.ndarray: Scaled feature matrix
        """
        if not self.is_fitted:
            raise RuntimeError("FeatureEngineer must be fitted before transform.")
        
        feature_matrix = self._build_raw_features(df)
        return self.scaler.transform(feature_matrix)
    
    def fit_transform(self, df):
        """
        Fit and transform in one step.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            np.ndarray: Scaled feature matrix
        """
        self.fit(df)
        return self.transform(df)
    
    def transform_single(self, year, kms_driven, fuel_type, 
                          transmission, owner, condition_score):
        """
        Transform a single prediction input.
        
        Used during inference when the user provides individual values.
        
        Args:
            year: int, year of manufacture
            kms_driven: int, kilometers driven
            fuel_type: str, fuel type
            transmission: str, transmission type
            owner: str, owner type
            condition_score: float, 0.0-1.0 condition from CNN
            
        Returns:
            np.ndarray: Scaled feature vector of shape (1, n_features)
        """
        if not self.is_fitted:
            raise RuntimeError("FeatureEngineer must be fitted before transform.")
        
        # ─── Encode categorical features ────────────────────────
        fuel_enc = self._safe_encode("fuel_type", fuel_type)
        trans_enc = self._safe_encode("transmission", transmission)
        owner_enc = self._safe_encode("owner", owner)
        
        # ─── Build feature vector ───────────────────────────────
        features = np.array([[
            year, kms_driven, condition_score,
            fuel_enc, trans_enc, owner_enc
        ]])
        
        # ─── Scale features ─────────────────────────────────────
        return self.scaler.transform(features)
    
    def _build_raw_features(self, df):
        """
        Build raw feature matrix from DataFrame (before scaling).
        
        Combines numerical features with encoded categorical features.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            np.ndarray: Unscaled feature matrix
        """
        features = []
        
        # ─── Add numerical features ─────────────────────────────
        for col in NUMERICAL_FEATURES:
            features.append(df[col].values.reshape(-1, 1))
        
        # ─── Add encoded categorical features ───────────────────
        for col in CATEGORICAL_FEATURES:
            encoded = self.label_encoders[col].transform(df[col].astype(str))
            features.append(encoded.reshape(-1, 1))
        
        return np.hstack(features)
    
    def _safe_encode(self, feature_name, value):
        """
        Safely encode a categorical value, handling unseen categories.
        
        If the value was not seen during training, returns -1.
        
        Args:
            feature_name: Name of the categorical feature
            value: Value to encode
            
        Returns:
            int: Encoded value
        """
        le = self.label_encoders.get(feature_name)
        if le is None:
            return -1
        
        try:
            return le.transform([str(value)])[0]
        except ValueError:
            # ─── Return -1 for unseen categories ────────────────
            return -1
    
    def save(self):
        """
        Save fitted encoders and scaler to disk.
        
        Saves:
        - Label encoders dict → label_encoders.pkl
        - StandardScaler → scaler.pkl
        """
        joblib.dump(self.label_encoders, LABEL_ENCODERS_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        print(f"  Saved label encoders to: {LABEL_ENCODERS_PATH}")
        print(f"  Saved scaler to: {SCALER_PATH}")
    
    def load(self):
        """
        Load previously saved encoders and scaler from disk.
        
        Returns:
            self: For method chaining
        """
        if os.path.exists(LABEL_ENCODERS_PATH) and os.path.exists(SCALER_PATH):
            self.label_encoders = joblib.load(LABEL_ENCODERS_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            self.is_fitted = True
            print("  Loaded feature engineering artifacts.")
        else:
            raise FileNotFoundError(
                "Feature engineering artifacts not found. "
                "Run training pipeline first."
            )
        return self
    
    def get_feature_names(self):
        """
        Get ordered list of feature names.
        
        Returns:
            list: Feature names in order
        """
        return NUMERICAL_FEATURES + [f"{c}_encoded" for c in CATEGORICAL_FEATURES]
