"""
Flask Application - Used Car Price Prediction
Complete REST API with prediction, admin panel, history, and authentication.
"""

import os
import sys
import json
import datetime
import hashlib
import secrets
import numpy as np
import pandas as pd
import joblib
from functools import wraps

from flask import (
    Flask, render_template, request, jsonify, redirect,
    url_for, session, flash, send_from_directory
)
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ── App Configuration ────────────────────────────────────────
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///usedcars.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'data')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

CORS(app)
db = SQLAlchemy(app)

# ── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')

# ── Database Models ──────────────────────────────────────────

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    def set_password(self, password):
        self.password_hash = hashlib.sha256(password.encode()).hexdigest()

    def check_password(self, password):
        return self.password_hash == hashlib.sha256(password.encode()).hexdigest()


class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    brand = db.Column(db.String(50))
    model_name = db.Column(db.String(50))
    year = db.Column(db.Integer)
    fuel_type = db.Column(db.String(20))
    transmission = db.Column(db.String(20))
    owner_type = db.Column(db.String(30))
    km_driven = db.Column(db.Integer)
    engine_cc = db.Column(db.Integer)
    power_bhp = db.Column(db.Float)
    mileage = db.Column(db.Float)
    seats = db.Column(db.Integer)
    location = db.Column(db.String(50))
    predicted_price = db.Column(db.Float)
    confidence = db.Column(db.Float)
    model_used = db.Column(db.String(30))
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)


# ── Load ML Model ───────────────────────────────────────────

ml_models = {}
scaler = None
label_encoders = None
feature_cols = None
model_metadata = None


def load_ml_models():
    """Load all trained models and preprocessing artifacts."""
    global ml_models, scaler, label_encoders, feature_cols, model_metadata

    try:
        # Load metadata
        meta_path = os.path.join(MODEL_DIR, 'model_metadata.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                model_metadata = json.load(f)

        # Load scaler
        scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)

        # Load label encoders
        le_path = os.path.join(MODEL_DIR, 'label_encoders.pkl')
        if os.path.exists(le_path):
            label_encoders = joblib.load(le_path)

        # Load feature columns
        fc_path = os.path.join(MODEL_DIR, 'feature_columns.pkl')
        if os.path.exists(fc_path):
            feature_cols = joblib.load(fc_path)

        # Load models
        lr_path = os.path.join(MODEL_DIR, 'linear_regression.pkl')
        if os.path.exists(lr_path):
            ml_models['Linear Regression'] = joblib.load(lr_path)

        rf_path = os.path.join(MODEL_DIR, 'random_forest.pkl')
        if os.path.exists(rf_path):
            ml_models['Random Forest'] = joblib.load(rf_path)

        # Try loading ANN
        ann_path = os.path.join(MODEL_DIR, 'ann_model.h5')
        if os.path.exists(ann_path):
            try:
                os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
                from tensorflow.keras.models import load_model
                ml_models['ANN'] = load_model(ann_path)
            except ImportError:
                print("TensorFlow not available, skipping ANN model")

        print(f"✓ Loaded {len(ml_models)} models: {list(ml_models.keys())}")
        return True
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return False


def predict_price(input_data, model_name=None):
    """Make price prediction using specified model."""
    if not ml_models:
        return None, None, "Models not loaded"

    if model_name is None:
        model_name = model_metadata.get('best_model', 'Random Forest') if model_metadata else 'Random Forest'

    if model_name not in ml_models:
        model_name = list(ml_models.keys())[0]

    model = ml_models[model_name]

    try:
        # Encode categorical features
        brand_enc = label_encoders['Brand'].transform([input_data['brand']])[0]
        model_enc = label_encoders['Model'].transform([input_data['model']])[0]
        fuel_enc = label_encoders['Fuel_Type'].transform([input_data['fuel_type']])[0]
        trans_enc = label_encoders['Transmission'].transform([input_data['transmission']])[0]
        owner_enc = label_encoders['Owner_Type'].transform([input_data['owner_type']])[0]
        location_enc = label_encoders['Location'].transform([input_data['location']])[0]

        car_age = 2025 - int(input_data['year'])

        # Build feature vector in same order as training
        features = np.array([[
            int(input_data['year']),
            int(input_data['km_driven']),
            int(input_data['engine_cc']),
            float(input_data['power_bhp']),
            float(input_data['mileage']),
            int(input_data['seats']),
            car_age,
            brand_enc,
            model_enc,
            fuel_enc,
            trans_enc,
            owner_enc,
            location_enc
        ]])

        # Scale
        features_scaled = scaler.transform(features)

        # Predict
        if model_name == 'ANN':
            prediction = model.predict(features_scaled, verbose=0).flatten()[0]
        else:
            prediction = model.predict(features_scaled)[0]

        # Ensure minimum price floor (avoid unrealistic zero/negative)
        prediction = max(50000, prediction)

        # Calculate confidence based on model R² and input validity
        base_confidence = model_metadata['metrics'].get(model_name, {}).get('R2', 0.8) if model_metadata else 0.8
        # Adjust confidence based on car age (newer = more confident)
        age_factor = max(0.7, 1 - car_age * 0.015)
        confidence = round(base_confidence * age_factor * 100, 1)
        confidence = min(98, max(50, confidence))

        return prediction, confidence, model_name

    except Exception as e:
        return None, None, str(e)


# ── Auth Helpers ─────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.is_json:
                return jsonify({'error': 'Authentication required'}), 401
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        user = User.query.get(session['user_id'])
        if not user or not user.is_admin:
            flash('Admin access required', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated


# ── Routes ───────────────────────────────────────────────────

@app.route('/')
def index():
    """Main prediction page."""
    encoders_info = model_metadata.get('encoders_info', {}) if model_metadata else {}
    models_available = list(ml_models.keys())
    metrics = model_metadata.get('metrics', {}) if model_metadata else {}
    return render_template('index.html',
                           encoders_info=encoders_info,
                           models_available=models_available,
                           metrics=metrics)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction from form or API."""
    try:
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        # Extract input
        input_data = {
            'brand': data.get('brand', ''),
            'model': data.get('model', ''),
            'year': data.get('year', 2020),
            'fuel_type': data.get('fuel_type', ''),
            'transmission': data.get('transmission', ''),
            'owner_type': data.get('owner_type', ''),
            'km_driven': data.get('km_driven', 0),
            'engine_cc': data.get('engine_cc', 1200),
            'power_bhp': data.get('power_bhp', 80),
            'mileage': data.get('mileage', 18),
            'seats': data.get('seats', 5),
            'location': data.get('location', ''),
        }

        model_choice = data.get('model_choice', None)
        price, confidence, model_used = predict_price(input_data, model_choice)

        if price is None:
            error_msg = model_used  # Contains error message
            if request.is_json:
                return jsonify({'error': error_msg}), 400
            flash(f'Prediction failed: {error_msg}', 'error')
            return redirect(url_for('index'))

        # Save to history
        try:
            history = PredictionHistory(
                user_id=session.get('user_id'),
                brand=input_data['brand'],
                model_name=input_data['model'],
                year=int(input_data['year']),
                fuel_type=input_data['fuel_type'],
                transmission=input_data['transmission'],
                owner_type=input_data['owner_type'],
                km_driven=int(input_data['km_driven']),
                engine_cc=int(input_data['engine_cc']),
                power_bhp=float(input_data['power_bhp']),
                mileage=float(input_data['mileage']),
                seats=int(input_data['seats']),
                location=input_data['location'],
                predicted_price=float(price),
                confidence=float(confidence),
                model_used=model_used
            )
            db.session.add(history)
            db.session.commit()
        except Exception as e:
            print(f"Error saving history: {e}")
            db.session.rollback()

        result = {
            'price': round(float(price)),
            'price_lakhs': round(float(price) / 100000, 2),
            'confidence': float(confidence),
            'model_used': model_used,
            'input': input_data
        }

        if request.is_json:
            return jsonify(result)

        return render_template('result.html', result=result,
                               metrics=model_metadata.get('metrics', {}) if model_metadata else {})

    except Exception as e:
        if request.is_json:
            return jsonify({'error': str(e)}), 500
        flash(f'Error: {str(e)}', 'error')
        return redirect(url_for('index'))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for prediction."""
    if not request.is_json:
        return jsonify({'error': 'Content-Type must be application/json'}), 400

    data = request.get_json()
    required = ['brand', 'model', 'year', 'fuel_type', 'transmission',
                 'owner_type', 'km_driven', 'engine_cc', 'power_bhp',
                 'mileage', 'seats', 'location']

    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {", ".join(missing)}'}), 400

    model_choice = data.get('model_choice', None)
    price, confidence, model_used = predict_price(data, model_choice)

    if price is None:
        return jsonify({'error': model_used}), 400

    return jsonify({
        'status': 'success',
        'predicted_price': round(float(price)),
        'price_formatted': f"₹{round(float(price)):,}",
        'price_lakhs': round(float(price) / 100000, 2),
        'confidence_percent': float(confidence),
        'model_used': model_used,
        'input_received': data
    })


@app.route('/api/models', methods=['GET'])
def api_models():
    """Get available models and their metrics."""
    return jsonify({
        'models': list(ml_models.keys()),
        'best_model': model_metadata.get('best_model', '') if model_metadata else '',
        'metrics': model_metadata.get('metrics', {}) if model_metadata else {},
        'dataset_info': {
            'total_size': model_metadata.get('dataset_size', 0) if model_metadata else 0,
            'train_size': model_metadata.get('train_size', 0) if model_metadata else 0,
            'test_size': model_metadata.get('test_size', 0) if model_metadata else 0,
        }
    })


@app.route('/api/options', methods=['GET'])
def api_options():
    """Get all available options for dropdowns."""
    encoders_info = model_metadata.get('encoders_info', {}) if model_metadata else {}
    return jsonify(encoders_info)


@app.route('/api/brands/<brand>/models', methods=['GET'])
def api_brand_models(brand):
    """Get models for a specific brand."""
    encoders_info = model_metadata.get('encoders_info', {}) if model_metadata else {}
    # We need to look up from our data
    data_path = os.path.join(BASE_DIR, 'data', 'used_cars.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        models = sorted(df[df['Brand'] == brand]['Model'].unique().tolist())
        return jsonify({'brand': brand, 'models': models})
    return jsonify({'brand': brand, 'models': []})


@app.route('/visualizations')
def visualizations():
    """Visualization dashboard page."""
    return render_template('visualizations.html')


@app.route('/history')
def history():
    """Prediction history page."""
    page = request.args.get('page', 1, type=int)
    per_page = 20
    predictions = PredictionHistory.query.order_by(
        PredictionHistory.created_at.desc()
    ).paginate(page=page, per_page=per_page, error_out=False)
    return render_template('history.html', predictions=predictions)


@app.route('/api/history', methods=['GET'])
def api_history():
    """Get prediction history as JSON."""
    limit = request.args.get('limit', 50, type=int)
    predictions = PredictionHistory.query.order_by(
        PredictionHistory.created_at.desc()
    ).limit(limit).all()

    return jsonify([{
        'id': p.id,
        'brand': p.brand,
        'model': p.model_name,
        'year': p.year,
        'predicted_price': p.predicted_price,
        'confidence': p.confidence,
        'model_used': p.model_used,
        'created_at': p.created_at.strftime('%Y-%m-%d %H:%M:%S')
    } for p in predictions])


# ── Auth Routes ──────────────────────────────────────────────

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')

        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['is_admin'] = user.is_admin
            flash('Logged in successfully!', 'success')
            return redirect(url_for('index'))
        flash('Invalid credentials', 'error')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')

        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
        elif len(password) < 4:
            flash('Password must be at least 4 characters', 'error')
        else:
            user = User(username=username)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out', 'info')
    return redirect(url_for('index'))


# ── Admin Routes ─────────────────────────────────────────────

@app.route('/admin')
@admin_required
def admin():
    """Admin panel."""
    stats = {
        'total_predictions': PredictionHistory.query.count(),
        'total_users': User.query.count(),
        'models_loaded': list(ml_models.keys()),
        'dataset_size': model_metadata.get('dataset_size', 0) if model_metadata else 0,
    }
    return render_template('admin.html', stats=stats)


@app.route('/admin/upload', methods=['POST'])
@admin_required
def admin_upload():
    """Upload new dataset."""
    if 'dataset' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('admin'))

    file = request.files['dataset']
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('admin'))

    if file and file.filename.endswith('.csv'):
        filename = secure_filename('used_cars.csv')
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
        flash('Dataset uploaded! Please retrain the model.', 'success')
    else:
        flash('Please upload a CSV file', 'error')

    return redirect(url_for('admin'))


@app.route('/admin/retrain', methods=['POST'])
@admin_required
def admin_retrain():
    """Retrain models."""
    try:
        import subprocess
        train_script = os.path.join(MODEL_DIR, 'train_model.py')
        result = subprocess.run([sys.executable, train_script],
                                capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            load_ml_models()
            flash('Models retrained successfully!', 'success')
        else:
            flash(f'Training error: {result.stderr[:500]}', 'error')
    except Exception as e:
        flash(f'Error: {str(e)}', 'error')

    return redirect(url_for('admin'))


@app.route('/api/docs')
def api_docs():
    """API documentation page."""
    return render_template('api_docs.html')


@app.route('/api/trend', methods=['GET'])
def api_trend():
    """Price trend analysis."""
    brand = request.args.get('brand', None)
    data_path = os.path.join(BASE_DIR, 'data', 'used_cars.csv')

    if not os.path.exists(data_path):
        return jsonify({'error': 'Dataset not found'}), 404

    df = pd.read_csv(data_path)
    if brand:
        df = df[df['Brand'] == brand]

    trend = df.groupby('Year').agg(
        avg_price=('Price', 'mean'),
        count=('Price', 'count'),
        min_price=('Price', 'min'),
        max_price=('Price', 'max')
    ).reset_index()

    return jsonify({
        'brand': brand or 'All',
        'trend': trend.to_dict(orient='records')
    })


# ── Initialize ───────────────────────────────────────────────

def init_db():
    """Create tables and default admin user."""
    with app.app_context():
        db.create_all()

        # Create default admin if not exists
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', is_admin=True)
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()
            print("✓ Default admin created (admin / admin123)")


if __name__ == '__main__':
    print("\n🚗 Used Car Price Prediction System")
    print("=" * 45)

    # Initialize database
    init_db()

    # Load ML models
    models_loaded = load_ml_models()

    if not models_loaded:
        print("\n⚠ No trained models found!")
        print("  Run 'python model/train_model.py' first to train models.")
        print("  Starting server anyway (predictions won't work until models are trained).\n")

    print("\n🌐 Server starting at http://127.0.0.1:5000")
    print("📊 API Docs at http://127.0.0.1:5000/api/docs")
    print("🔑 Admin: admin / admin123\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
