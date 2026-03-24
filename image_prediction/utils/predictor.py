"""
predictor.py — Unified Prediction Pipeline
============================================
Combines CNN condition detection + Random Forest price prediction
into a single easy-to-use predictor class.

This is the main inference module used by the Streamlit app.
"""

import os
import sys
import json
import numpy as np
import joblib

# ─── Add parent directory to path for config import ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CNN_MODEL_PATH, PRICE_MODEL_PATH, METADATA_PATH,
    CNN_CLASSES, CONDITION_SCORE_MAP, IMG_SIZE
)
from utils.image_processor import ImageProcessor
from utils.feature_engineer import FeatureEngineer

# ─── Try importing TensorFlow ───────────────────────────────────
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class CarPricePredictor:
    """
    End-to-end car price prediction pipeline.
    
    Flow:
    1. Accept car image + feature inputs
    2. CNN: Detect condition from image → condition_score
    3. Feature Engineering: Encode & scale all features
    4. Random Forest: Predict selling price
    5. Return price + confidence + condition details
    """
    
    def __init__(self):
        """Initialize the predictor with empty models."""
        self.cnn_model = None
        self.price_model = None
        self.feature_engineer = FeatureEngineer()
        self.metadata = None
        self.is_loaded = False
    
    def load_models(self):
        """
        Load all trained models and artifacts from disk.
        
        Loads:
        - CNN model (MobileNetV2-based condition classifier)
        - Random Forest price prediction model
        - Feature engineering artifacts (encoders, scaler)
        - Model metadata (metrics, training info)
        
        Returns:
            bool: True if all models loaded successfully
        """
        try:
            # ─── Load CNN condition classifier ───────────────────
            if TF_AVAILABLE and os.path.exists(CNN_MODEL_PATH):
                self.cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
                print("  [OK] CNN condition model loaded")
            else:
                print("  [WARN] CNN model not available — using heuristic scorer")
            
            # ─── Load Random Forest price model ──────────────────
            if os.path.exists(PRICE_MODEL_PATH):
                self.price_model = joblib.load(PRICE_MODEL_PATH)
                print("  [OK] Random Forest price model loaded")
            else:
                raise FileNotFoundError("Price model not found. Train first.")
            
            # ─── Load feature engineering artifacts ──────────────
            self.feature_engineer.load()
            
            # ─── Load metadata ───────────────────────────────────
            if os.path.exists(METADATA_PATH):
                with open(METADATA_PATH, "r") as f:
                    self.metadata = json.load(f)
            
            self.is_loaded = True
            return True
            
        except Exception as e:
            print(f"  [ERROR] Failed to load models: {e}")
            return False
    
    def predict_condition(self, image):
        """
        Predict car condition from image using CNN.
        
        If CNN model is not available, falls back to a heuristic
        based on image brightness and edge density.
        
        Args:
            image: PIL Image or file-like object
            
        Returns:
            dict: {
                'condition': str ('good'/'average'/'bad'),
                'score': float (0.0-1.0),
                'probabilities': dict,
                'method': str ('cnn' or 'heuristic')
            }
        """
        # ─── Preprocess image ────────────────────────────────────
        img_processed = ImageProcessor.preprocess_for_cnn(image)
        
        if self.cnn_model is not None:
            # ─── CNN-based prediction ────────────────────────────
            predictions = self.cnn_model.predict(img_processed, verbose=0)[0]
            
            # ─── Get predicted class ─────────────────────────────
            predicted_idx = np.argmax(predictions)
            condition = CNN_CLASSES[predicted_idx]
            
            # ─── Build probability dict ──────────────────────────
            probabilities = {
                CNN_CLASSES[i]: round(float(predictions[i]) * 100, 1)
                for i in range(len(CNN_CLASSES))
            }
            
            # ─── Map condition to numerical score ────────────────
            score = CONDITION_SCORE_MAP[condition]
            
            return {
                "condition": condition,
                "score": score,
                "probabilities": probabilities,
                "method": "cnn"
            }
        else:
            # ─── Heuristic fallback ──────────────────────────────
            return self._heuristic_condition(image)
    
    def _heuristic_condition(self, image):
        """
        Fallback condition assessment using image statistics.
        
        Uses brightness and edge density to estimate condition:
        - Bright, smooth images → Good
        - Medium brightness, some edges → Average
        - Dark, noisy images → Bad
        
        Args:
            image: PIL Image
            
        Returns:
            dict: Condition assessment results
        """
        # ─── Extract image features ──────────────────────────────
        features = ImageProcessor.extract_image_features(image)
        brightness = features["brightness"]
        edge_density = features["edge_density"]
        
        # ─── Score based on brightness and edge density ──────────
        # Higher brightness + lower edges = better condition
        raw_score = (brightness * 0.6) + ((1 - edge_density) * 0.4)
        
        # ─── Map to condition class ──────────────────────────────
        if raw_score >= 0.55:
            condition = "good"
        elif raw_score >= 0.40:
            condition = "average"
        else:
            condition = "bad"
        
        score = CONDITION_SCORE_MAP[condition]
        
        # ─── Approximate probabilities ───────────────────────────
        probabilities = {
            "good": round(max(0, (raw_score - 0.3) / 0.4) * 100, 1),
            "average": round(max(0, 1 - abs(raw_score - 0.45) / 0.2) * 50, 1),
            "bad": round(max(0, (0.5 - raw_score) / 0.3) * 100, 1),
        }
        
        # ─── Normalize probabilities ─────────────────────────────
        total = sum(probabilities.values()) or 1
        probabilities = {k: round(v / total * 100, 1) for k, v in probabilities.items()}
        
        return {
            "condition": condition,
            "score": score,
            "probabilities": probabilities,
            "method": "heuristic"
        }
    
    def predict_price(self, year, kms_driven, fuel_type, transmission,
                      owner, condition_score):
        """
        Predict car selling price using Random Forest.
        
        Args:
            year: int, year of manufacture
            kms_driven: int, kilometers driven
            fuel_type: str, fuel type
            transmission: str, transmission type
            owner: str, owner type
            condition_score: float, condition from CNN (0.0-1.0)
            
        Returns:
            dict: {
                'price': float,
                'price_formatted': str,
                'price_lakhs': float
            }
        """
        if self.price_model is None:
            raise RuntimeError("Price model not loaded.")
        
        # ─── Transform features ──────────────────────────────────
        features = self.feature_engineer.transform_single(
            year, kms_driven, fuel_type, transmission,
            owner, condition_score
        )
        
        # ─── Predict price ───────────────────────────────────────
        price = self.price_model.predict(features)[0]
        
        # ─── Ensure minimum floor ────────────────────────────────
        price = max(50000, price)
        
        return {
            "price": round(float(price)),
            "price_formatted": f"Rs.{round(float(price)):,}",
            "price_lakhs": round(float(price) / 100000, 2)
        }
    
    def predict(self, image, year, kms_driven, fuel_type,
                transmission, owner):
        """
        Full end-to-end prediction: Image → Condition → Price.
        
        This is the main method called by the Streamlit app.
        
        Args:
            image: PIL Image or file upload
            year: int
            kms_driven: int
            fuel_type: str
            transmission: str
            owner: str
            
        Returns:
            dict: Complete prediction results including condition
                  assessment, price prediction, and metadata
        """
        if not self.is_loaded:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        # ─── Step 1: Detect condition from image ─────────────────
        condition_result = self.predict_condition(image)
        
        # ─── Step 2: Predict price using all features ────────────
        price_result = self.predict_price(
            year=year,
            kms_driven=kms_driven,
            fuel_type=fuel_type,
            transmission=transmission,
            owner=owner,
            condition_score=condition_result["score"]
        )
        
        # ─── Step 3: Calculate confidence ────────────────────────
        r2 = self.metadata.get("rf_r2", 0.85) if self.metadata else 0.85
        confidence = round(r2 * 100 * (0.9 + condition_result["score"] * 0.1), 1)
        confidence = min(98, max(40, confidence))
        
        # ─── Step 4: Combine all results ─────────────────────────
        return {
            "condition": condition_result,
            "price": price_result,
            "confidence": confidence,
            "input": {
                "year": year,
                "kms_driven": kms_driven,
                "fuel_type": fuel_type,
                "transmission": transmission,
                "owner": owner
            },
            "model_info": {
                "cnn_method": condition_result["method"],
                "price_model": "Random Forest Regressor",
                "rf_r2": self.metadata.get("rf_r2") if self.metadata else None
            }
        }
    
    def get_model_info(self):
        """
        Get information about loaded models.
        
        Returns:
            dict: Model metadata and availability status
        """
        return {
            "cnn_available": self.cnn_model is not None,
            "price_model_available": self.price_model is not None,
            "tensorflow_available": TF_AVAILABLE,
            "metadata": self.metadata,
            "is_loaded": self.is_loaded
        }
