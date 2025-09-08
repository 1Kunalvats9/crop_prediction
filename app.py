import pandas as pd
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# Initialize the Flask application
app = Flask(__name__)
CORS(app) 

# --- LOAD PRODUCTION PREDICTION MODEL (MODEL 1) ---
try:
    production_model = joblib.load('crop_production_model.joblib')
    production_encoders = joblib.load('data_encoders.joblib')
    print("✅ [Model 1] Production model and encoders loaded successfully.")
except FileNotFoundError:
    print("❌ [Model 1] Production model or encoder files not found.")
    production_model = None

# --- LOAD CROP RECOMMENDATION MODEL (MODEL 2) ---
try:
    recommender_model = joblib.load('crop_recommender_model.joblib')
    recommender_encoder = joblib.load('crop_label_encoder.joblib')
    print("✅ [Model 2] Recommender model and encoder loaded successfully.")
except FileNotFoundError:
    print("❌ [Model 2] Recommender model or encoder files not found.")
    recommender_model = None

# --- API ROUTES ---

@app.route("/", methods=['GET'])
def home():
    return "Welcome to the Crop API. Use /predict for production and /recommend for crop suggestions."

# --- ROUTE FOR PRODUCTION PREDICTION (MODEL 1) ---
@app.route('/predict', methods=['POST'])
def predict():
    if production_model is None:
        return jsonify({'error': 'Production model is not loaded'}), 500
    
    data = request.get_json()
    print(f"Received data for /predict: {data}")
    new_data = pd.DataFrame([data])
    encoded_data = new_data.copy()

    # Encode categorical features
    for col, le in production_encoders.items():
        value_to_transform = new_data[col].iloc[0]
        if value_to_transform in le.classes_:
            encoded_data[col] = le.transform([value_to_transform])[0]
        else:
            encoded_data[col] = -1 # Handle unknown categories

    try:
        prediction = production_model.predict(encoded_data)
        return jsonify({'prediction': prediction[0]})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- ROUTE FOR CROP RECOMMENDATION (MODEL 2) ---
@app.route('/recommend', methods=['POST'])
def recommend():
    if recommender_model is None:
        return jsonify({'error': 'Recommender model is not loaded'}), 500
        
    data = request.get_json()
    print(f"Received data for /recommend: {data}")
    
    # Create a DataFrame in the correct order for the model
    try:
        new_data = pd.DataFrame([{
            'N': data['N'], 
            'P': data['P'], 
            'K': data['K'], 
            'temperature': data['temperature'], 
            'humidity': data['humidity'], 
            'ph': data['ph'], 
            'rainfall': data['rainfall']
        }])
    except KeyError as e:
        return jsonify({'error': f'Missing value: {str(e)}'}), 400

    try:
        # Get prediction probabilities and the top prediction
        probabilities = recommender_model.predict_proba(new_data)
        encoded_prediction = recommender_model.predict(new_data)
        
        # Decode the prediction to get the crop name
        crop_name = recommender_encoder.inverse_transform(encoded_prediction)
        
        # Calculate confidence
        confidence = np.max(probabilities) * 100
        
        return jsonify({
            'recommendation': crop_name[0],
            'confidence': f"{confidence:.2f}%"
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Run the app
if __name__ == '__main__':
    app.run(debug=True, port=5000)
