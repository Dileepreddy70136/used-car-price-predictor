import os
import sys
import json
import uuid
import secrets
from flask import (
    Flask, render_template, request, jsonify, 
    url_for, session, flash, send_from_directory
)
from werkzeug.utils import secure_filename
from vision_engine import VisionPredictor

# ─── App Configuration ────────────────────────────────────────
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# ─── Initialize Predictor ───────────────────────────────────
predictor = VisionPredictor(MODEL_DIR)
predictor.load()

# ─── Routes ───────────────────────────────────────────────────

@app.route('/')
def index():
    """Main page with image upload and features."""
    # Provide available categorical options from the loaded predictor
    options = {}
    if predictor.label_encoders:
        for col, le in predictor.label_encoders.items():
            options[col] = sorted(le.classes_.tolist())
    
    return render_template('index.html', options=options)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction: Image → Condition → Price."""
    try:
        if 'car_image' not in request.files:
            return jsonify({'status': 'error', 'message': 'No image uploaded'}), 400
        
        file = request.files['car_image']
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'Empty file'}), 400

        # Save image securely
        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(temp_path)

        # 1. Detect condition from image
        condition, score, probs = predictor.predict_condition(temp_path)

        # 2. Extract features from form
        features = {
            'year': request.form.get('year', 2020),
            'km_driven': request.form.get('km_driven', 50000),
            'brand': request.form.get('brand', ''),
            'model': request.form.get('model', ''),
            'fuel_type': request.form.get('fuel_type', ''),
            'transmission': request.form.get('transmission', ''),
            'owner_type': request.form.get('owner_type', '')
        }

        # 3. Predict price
        price = predictor.predict_price(features, score)

        if price is None:
            return jsonify({'status': 'error', 'message': 'Model not trained or error occurred'}), 500

        # Confidence based on condition and RF metadata (if available)
        confidence = 0.82 # Mock confidence for now
        
        result = {
            'status': 'success',
            'image_url': url_for('static', filename=f'uploads/{filename}'),
            'condition': condition,
            'condition_probs': {
                'bad': round(float(probs[0]) * 100, 1),
                'average': round(float(probs[1]) * 100, 1),
                'good': round(float(probs[2]) * 100, 1)
            },
            'condition_score': round(score, 2),
            'prediction': {
                'price': f"₹{price:,}",
                'price_lakhs': f"{round(price / 100000, 2)} Lakhs",
                'confidence': f"{round(confidence * 100, 1)}%"
            },
            'input': features
        }

        return jsonify(result)

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    print("\n🚗 Modern Image Prediction — AI-Powered Flask System")
    print("=" * 45)
    print("\n🌐 Server starting at http://127.0.0.1:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
