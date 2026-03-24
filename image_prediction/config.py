"""
config.py — Central Configuration for Image-Based Car Price Prediction
======================================================================
All constants, paths, and hyperparameters in one place.
"""

import os

# ─── Project Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation", "plots")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_images")
DAMAGE_IMG_DIR = os.path.join(DATA_DIR, "damage_images")

# Create directories if they don't exist
for d in [DATA_DIR, MODEL_DIR, EVAL_DIR, SAMPLE_DIR, DAMAGE_IMG_DIR]:
    os.makedirs(d, exist_ok=True)
for sub in ["good", "average", "bad"]:
    os.makedirs(os.path.join(DAMAGE_IMG_DIR, sub), exist_ok=True)

# ─── Dataset Paths ───────────────────────────────────────────────
CAR_DATA_CSV = os.path.join(DATA_DIR, "car_data.csv")

# ─── Model Save Paths ───────────────────────────────────────────
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "condition_model.h5")
PRICE_MODEL_PATH = os.path.join(MODEL_DIR, "price_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
LABEL_ENCODERS_PATH = os.path.join(MODEL_DIR, "label_encoders.pkl")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

# ─── CNN Hyperparameters ─────────────────────────────────────────
IMG_SIZE = (224, 224)               # MobileNetV2 input size
IMG_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
CNN_EPOCHS = 15
CNN_LEARNING_RATE = 0.0001
CNN_CLASSES = ["bad", "average", "good"]  # alphabetical order for ImageDataGenerator
NUM_CNN_CLASSES = 3

# ─── Condition Score Mapping ─────────────────────────────────────
# Maps CNN prediction to a numerical score used by price model
CONDITION_SCORE_MAP = {
    "good": 1.0,
    "average": 0.5,
    "bad": 0.2
}

# ─── Random Forest Hyperparameters ───────────────────────────────
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 20
RF_MIN_SAMPLES_SPLIT = 5
RF_RANDOM_STATE = 42
TEST_SIZE = 0.2

# ─── Feature Columns ────────────────────────────────────────────
CATEGORICAL_FEATURES = ["fuel_type", "transmission", "owner"]
NUMERICAL_FEATURES = ["year", "kms_driven", "condition_score"]
TARGET_COLUMN = "selling_price"

# ─── Car Data Constants (for synthetic dataset) ─────────────────
CAR_BRANDS = [
    "Maruti", "Hyundai", "Honda", "Toyota", "Tata",
    "Mahindra", "Ford", "Volkswagen", "Kia", "Renault",
    "BMW", "Mercedes", "Audi", "Skoda", "MG"
]

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "Electric"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNERS = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above"]

# ─── Streamlit UI Config ────────────────────────────────────────
APP_TITLE = "🚗 AI Car Price Predictor"
APP_SUBTITLE = "Upload a car image + enter features → Get instant price prediction"
APP_ICON = "🚗"
CURRENCY_SYMBOL = "₹"
