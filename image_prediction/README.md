# 🚗 Image-Based Used Car Price Prediction

> **AI-powered car price prediction** combining Computer Vision (CNN) with Machine Learning (Random Forest)

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-red.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green.svg)

## 📋 Overview

A production-ready system that predicts used car selling prices by combining **image-based condition detection** with **structured car features**:

1. **CNN (MobileNetV2 Transfer Learning)** — Analyzes uploaded car photos to classify condition as Good, Average, or Bad
2. **Random Forest Regressor** — Combines image-derived condition score with car features to predict price

## 🏗️ Architecture

```
User Upload (Car Image)
        │
        ▼
┌───────────────────┐
│  Image Processor   │  ← Resize, Normalize, Preprocess
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  MobileNetV2 CNN  │  ← Transfer Learning (ImageNet weights)
│  Condition Model  │     3 Classes: Good / Average / Bad
└────────┬──────────┘
         │
         ▼
   Condition Score (0.0 - 1.0)
         │
         │  + User Input Features:
         │    • Year
         │    • KMs Driven
         │    • Fuel Type
         │    • Transmission
         │    • Owner Type
         │
         ▼
┌───────────────────┐
│  Feature Engineer  │  ← Label Encoding + Standard Scaling
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Random Forest     │  ← Hyperparameter-tuned Regressor
│  Price Predictor   │
└────────┬──────────┘
         │
         ▼
   Predicted Price (₹)
```

## 📁 Folder Structure

```
image_prediction/
├── app.py                          # Streamlit frontend (main entry)
├── config.py                       # Central configuration
├── requirements.txt                # Dependencies
├── README.md                       # Documentation
│
├── data/
│   ├── generate_car_data.py        # Synthetic CarDekho dataset generator
│   ├── generate_damage_data.py     # Synthetic damage image generator
│   ├── car_data.csv                # Generated car dataset
│   └── damage_images/              # Training images
│       ├── good/                   # Well-maintained car images
│       ├── average/                # Average condition images
│       └── bad/                    # Damaged car images
│
├── models/
│   ├── train_cnn.py                # CNN training (MobileNetV2 transfer learning)
│   ├── train_price_model.py        # Random Forest training pipeline
│   ├── condition_model.h5          # Saved CNN model
│   ├── price_model.pkl             # Saved Random Forest model
│   ├── scaler.pkl                  # Feature scaler
│   ├── label_encoders.pkl          # Categorical encoders
│   └── model_metadata.json         # Model metrics & config
│
├── utils/
│   ├── __init__.py                 # Package exports
│   ├── image_processor.py          # Image preprocessing utilities
│   ├── feature_engineer.py         # Feature engineering pipeline
│   └── predictor.py                # Unified prediction pipeline
│
├── evaluation/
│   ├── evaluate_models.py          # Model evaluation report
│   └── plots/                      # Generated evaluation plots
│       ├── price_distribution.png
│       ├── price_vs_year.png
│       ├── price_vs_condition.png
│       ├── price_by_fuel.png
│       ├── correlation_heatmap.png
│       ├── condition_distribution.png
│       ├── predicted_vs_actual.png
│       ├── residual_distribution.png
│       ├── feature_importance.png
│       ├── metrics_summary.png
│       └── cnn_training_history.png
│
└── sample_images/                  # Test images
```

## 🚀 Quick Start

### 1. Setup

```bash
cd "image_prediction"

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Data

```bash
# Generate synthetic car dataset (6000 records)
python data/generate_car_data.py

# Generate synthetic car damage images (600 images)
python data/generate_damage_data.py
```

### 3. Train Models

```bash
# Train Random Forest price model (required)
python models/train_price_model.py

# Train CNN condition classifier (optional, needs TensorFlow)
python models/train_cnn.py
```

### 4. Run the App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 🧠 CNN Architecture (MobileNetV2)

```
MobileNetV2 Base (ImageNet, Frozen)
        │
        ▼
GlobalAveragePooling2D
        │
        ▼
Dense(128, ReLU) → BatchNorm → Dropout(0.3)
        │
        ▼
Dense(64, ReLU) → BatchNorm → Dropout(0.2)
        │
        ▼
Dense(3, Softmax) → [Good, Average, Bad]
```

- **Base Model:** MobileNetV2 pretrained on ImageNet (frozen)
- **Optimizer:** Adam (lr=0.0001)
- **Loss:** Categorical Crossentropy
- **Data Augmentation:** Rotation, shift, flip, zoom, brightness
- **Callbacks:** EarlyStopping, ReduceLROnPlateau

## 🌲 Random Forest Configuration

- **n_estimators:** 100-300 (GridSearchCV)
- **max_depth:** 15-25 (GridSearchCV)
- **Features:** year, kms_driven, condition_score, fuel_type, transmission, owner
- **Target:** selling_price (INR)

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error — average prediction error |
| **RMSE** | Root Mean Squared Error — penalizes large errors |
| **R² Score** | Coefficient of Determination — model accuracy |

Run evaluation report:
```bash
python evaluation/evaluate_models.py
```

## 🔄 Condition Score Mapping

| Image Condition | Score | Description |
|----------------|-------|-------------|
| **Good** | 1.0 | Clean body, no damage, bright paint |
| **Average** | 0.5 | Minor scratches, slight wear |
| **Bad** | 0.2 | Dents, rust, heavy damage |

## 📡 Using Real Datasets

### CarDekho Dataset
Download from [Kaggle CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho):
- Replace `data/car_data.csv` with the downloaded CSV
- Ensure columns match: `year`, `selling_price`, `kms_driven`, `fuel_type`, `transmission`, `owner`

### Car Damage Dataset
Download from [Kaggle Car Damage Detection](https://www.kaggle.com/datasets/anujms/car-damage-detection):
- Place images in `data/damage_images/good/`, `average/`, `bad/`
- Re-train CNN: `python models/train_cnn.py`

## 📝 License

MIT License — Educational and portfolio purposes.

---

**Built with ❤️ using Python, Streamlit, MobileNetV2, and Scikit-learn**
