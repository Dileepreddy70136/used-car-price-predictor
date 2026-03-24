import os
import sys
import json
import numpy as np
import joblib
from PIL import Image

# ─── Try importing TensorFlow ───────────────────────────────────
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class VisionPredictor:
    """
    Unified Vision + ML Predictor for Modern Used Car Price Prediction.
    Combines CNN condition detection with Random Forest price estimation.
    """

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.artifacts_path = os.path.join(model_dir, 'model_artifacts.pkl')
        self.cnn_path = os.path.join(model_dir, 'condition_model.h5')
        
        self.cnn_model = None
        self.price_model = None
        self.scaler = None
        self.label_encoders = None
        self.feature_cols = None
        self.is_loaded = False

    def load(self):
        """Load all models and artifacts."""
        try:
            # 1. Load CNN if available
            if TF_AVAILABLE and os.path.exists(self.cnn_path):
                self.cnn_model = tf.keras.models.load_model(self.cnn_path)
                print("✓ CNN Condition Model Loaded")
            
            # 2. Load ML Artifacts (RF + Scaler + Encoders)
            if os.path.exists(self.artifacts_path):
                artifacts = joblib.load(self.artifacts_path)
                self.price_model = artifacts.get('model')
                self.scaler = artifacts.get('scaler')
                self.label_encoders = artifacts.get('label_encoders')
                self.feature_cols = artifacts.get('feature_columns')
                print("✓ ML Price Model Artifacts Loaded")
                self.is_loaded = True
                return True
            else:
                print(f"✗ Artifacts not found at {self.artifacts_path}")
                return False
        except Exception as e:
            print(f"✗ Error loading VisionPredictor: {e}")
            return False

    def preprocess_image(self, image_path):
        """Prepare image for CNN."""
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        return np.expand_dims(img_array, axis=0)

    def predict_condition(self, image_path):
        """Detect car condition from image."""
        if self.cnn_model:
            processed_img = self.preprocess_image(image_path)
            preds = self.cnn_model.predict(processed_img, verbose=0)[0]
            classes = ['bad', 'average', 'good']
            condition = classes[np.argmax(preds)]
            # Map to numerical score for the price model
            score_map = {'bad': 0.2, 'average': 0.5, 'good': 1.0}
            return condition, score_map[condition], preds
        else:
            # Heuristic fallback if CNN is missing
            return "average", 0.5, [0.2, 0.6, 0.2]

    def predict_price(self, features, condition_score):
        """Predict price using Random Forest."""
        if not self.is_loaded:
            return None

        # Build feature vector
        # Order: Year, Kilometers_Driven, Condition_Score, Brand, Model, Fuel_Type, Transmission, Owner_Type
        try:
            inputs = [
                int(features['year']),
                int(features['km_driven']),
                float(condition_score)
            ]
            
            # Encode categorical features
            for col in ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner_Type']:
                val = features.get(col.lower(), '')
                if col in self.label_encoders:
                    try:
                        encoded = self.label_encoders[col].transform([val])[0]
                    except:
                        # Fallback for unknown categories
                        encoded = 0
                    inputs.append(encoded)
            
            # Scale
            X = np.array([inputs])
            X_scaled = self.scaler.transform(X)
            
            # Predict
            price = self.price_model.predict(X_scaled)[0]
            return max(50000, round(float(price)))
        except Exception as e:
            print(f"Error in price prediction: {e}")
            return None
