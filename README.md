# 🚗 Used Car Price Prediction System

> AI-powered used car price prediction using Artificial Neural Networks and Machine Learning

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Overview

A complete end-to-end web application that predicts used car resale prices in the Indian market using three ML models:
- **Linear Regression** — Baseline statistical model
- **Random Forest** — Ensemble tree-based model with hyperparameter tuning
- **Artificial Neural Network (ANN)** — Deep learning model with TensorFlow/Keras

## ✨ Features

- 🔮 **Instant Price Prediction** — Enter car details and get real-time estimates
- 🧠 **Multiple ML Models** — Compare predictions across 3 different algorithms
- 📊 **Data Analytics** — Interactive visualizations and trend analysis
- 📡 **REST API** — Full API with documentation for integration
- 🔐 **Authentication** — User login/registration and admin panel
- 📋 **Prediction History** — Track all past predictions
- ⚙️ **Admin Panel** — Upload datasets and retrain models
- 🌙 **Dark/Light Mode** — Premium UI with theme toggle
- 📱 **Responsive Design** — Works on all devices

## 🏗️ Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | HTML5, CSS3, JavaScript, Bootstrap 5 |
| **Backend** | Python, Flask, Flask-SQLAlchemy |
| **ML/AI** | Scikit-learn, TensorFlow/Keras, Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Database** | SQLite |

## 📁 Project Structure

```
Prediction Of Used Car Prices/
├── app.py                      # Flask application (main entry)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── model/                      # ML models & training
│   ├── train_model.py          # Complete training pipeline
│   ├── random_forest.pkl       # Saved Random Forest model
│   ├── linear_regression.pkl   # Saved Linear Regression model
│   ├── ann_model.h5            # Saved ANN model
│   ├── scaler.pkl              # Feature scaler
│   ├── label_encoders.pkl      # Categorical encoders
│   ├── feature_columns.pkl     # Feature column names
│   └── model_metadata.json     # Model metrics & info
│
├── data/                       # Dataset
│   ├── generate_dataset.py     # Synthetic data generator
│   └── used_cars.csv           # Training dataset
│
├── static/                     # Static files
│   ├── css/
│   │   └── style.css           # Complete CSS design system
│   ├── js/
│   │   └── main.js             # Client-side JavaScript
│   └── images/
│       └── plots/              # Generated visualizations
│
├── templates/                  # HTML templates (Jinja2)
│   ├── index.html              # Main prediction page
│   ├── result.html             # Prediction result page
│   ├── visualizations.html     # Analytics dashboard
│   ├── history.html            # Prediction history
│   ├── admin.html              # Admin panel
│   ├── login.html              # Login page
│   ├── register.html           # Registration page
│   └── api_docs.html           # API documentation
│
└── instance/                   # SQLite database (auto-created)
    └── usedcars.db
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone/Navigate to the project:**
   ```bash
   cd "Prediction Of Used Car Prices"
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   venv\Scripts\activate     # Windows
   # source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the dataset:**
   ```bash
   python data/generate_dataset.py
   ```

5. **Train the ML models:**
   ```bash
   python model/train_model.py
   ```
   This will:
   - Clean and preprocess the data
   - Generate visualizations
   - Train 3 models (Linear Regression, Random Forest, ANN)
   - Save models, scalers, and encoders
   - Print model comparison metrics

6. **Start the application:**
   ```bash
   python app.py
   ```

7. **Open in browser:**
   ```
   http://127.0.0.1:5000
   ```

### Default Credentials
- **Admin:** `admin` / `admin123`

## 🧠 ANN Architecture

```
Input Layer (13 features)
    │
    ▼
Dense(128, ReLU) → BatchNorm → Dropout(0.2)
    │
    ▼
Dense(64, ReLU) → BatchNorm → Dropout(0.2)
    │
    ▼
Dense(32, ReLU) → BatchNorm
    │
    ▼
Dense(1, Linear) → Output (Predicted Price)
```

- **Optimizer:** Adam (lr=0.001)
- **Loss Function:** Mean Squared Error
- **Callbacks:** EarlyStopping, ReduceLROnPlateau

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/predict` | Predict car price |
| `GET` | `/api/models` | Get models & metrics |
| `GET` | `/api/options` | Get dropdown options |
| `GET` | `/api/brands/{brand}/models` | Get car models for a brand |
| `GET` | `/api/history` | Get prediction history |
| `GET` | `/api/trend?brand=Maruti` | Get price trend data |

### Quick API Example

```python
import requests

response = requests.post("http://localhost:5000/api/predict", json={
    "brand": "Maruti",
    "model": "Swift",
    "year": 2018,
    "fuel_type": "Petrol",
    "transmission": "Manual",
    "owner_type": "First Owner",
    "km_driven": 45000,
    "engine_cc": 1197,
    "power_bhp": 83.1,
    "mileage": 21.4,
    "seats": 5,
    "location": "Mumbai"
})

print(response.json()['price_formatted'])  # ₹5,48,000
```

## 📊 Input Features

| Feature | Type | Description | Example |
|---------|------|-------------|---------|
| Brand | string | Car manufacturer | Maruti, Honda, BMW |
| Model | string | Car model name | Swift, City, X5 |
| Year | int | Year of manufacture | 2018 |
| Fuel_Type | string | Fuel type | Petrol, Diesel, CNG |
| Transmission | string | Gear type | Manual, Automatic |
| Owner_Type | string | Ownership history | First Owner, Second Owner |
| Kilometers_Driven | int | Odometer reading | 45000 |
| Engine_CC | int | Engine capacity | 1197 |
| Power_BHP | float | Brake horsepower | 83.1 |
| Mileage_kmpl | float | Fuel efficiency | 21.4 |
| Seats | int | Number of seats | 5 |
| Location | string | City of sale | Mumbai, Delhi |

## 🎯 Model Evaluation

Models are evaluated using:
- **MAE** (Mean Absolute Error)
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score** (Coefficient of Determination)

## 🚢 Deployment

### Using Gunicorn (Linux/macOS)
```bash
gunicorn app:app --bind 0.0.0.0:5000 --workers 4
```

### Using Render
1. Push to GitHub
2. Create new Web Service on Render
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `gunicorn app:app`

### Using Railway
1. Connect GitHub repository
2. Railway auto-detects Python
3. Add environment variables if needed

### Using Docker
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 5000
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000"]
```

## 📝 Dataset Format

If uploading your own dataset, the CSV should have these columns:

```csv
Brand,Model,Year,Fuel_Type,Transmission,Owner_Type,Kilometers_Driven,Engine_CC,Power_BHP,Mileage_kmpl,Seats,Location,Price
Maruti,Swift,2018,Petrol,Manual,First Owner,45000,1197,83.1,21.4,5,Mumbai,548000
```

## 🧪 Testing

### Test the API
```bash
# Test prediction endpoint
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"brand":"Maruti","model":"Swift","year":2018,"fuel_type":"Petrol","transmission":"Manual","owner_type":"First Owner","km_driven":45000,"engine_cc":1197,"power_bhp":83.1,"mileage":21.4,"seats":5,"location":"Mumbai"}'

# Test models endpoint
curl http://localhost:5000/api/models

# Test options endpoint
curl http://localhost:5000/api/options
```

## 📄 License

This project is for educational purposes. MIT License.

---

**Built with ❤️ using Python, Flask, TensorFlow, and Scikit-learn**
