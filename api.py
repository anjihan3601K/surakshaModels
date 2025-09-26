from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
import joblib
import os
import pickle
import logging

# Configure logging for production
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('disaster_prediction.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Production configuration
app.config['ENV'] = 'production'
app.config['DEBUG'] = False
app.config['TESTING'] = False

# Model paths
MODEL_PATHS = {
    'earthquake': r'C:\Users\User\OneDrive\Desktop\final\models\earthquake_model.pkl',
    'flood': r'C:\Users\User\OneDrive\Desktop\final\models\flood_prediction_model.joblib',
    'tsunami': r'C:\Users\User\OneDrive\Desktop\final\models\tsunami_model.pkl',
    'hurricane': r'C:\Users\User\OneDrive\Desktop\final\models\hurricane_prediction_model.joblib'
}

# Additional feature files
FEATURE_PATHS = {
    'tsunami': r'C:\Users\User\OneDrive\Desktop\final\TsunamiDetection\tsunami_features.pkl'
}

# State mappings for flood prediction
STATE_CODES = {
    0: 'Andaman and Nicobar Islands', 1: 'Andhra Pradesh', 2: 'Arunachal Pradesh', 3: 'Assam', 4: 'Bihar',
    5: 'Chandigarh', 6: 'Chhattisgarh', 7: 'Dadra and Nagar Haveli and Daman and Diu', 8: 'Delhi', 9: 'Goa',
    10: 'Gujarat', 11: 'Haryana', 12: 'Himachal Pradesh', 13: 'Jammu and Kashmir', 14: 'Jharkhand',
    15: 'Karnataka', 16: 'Kerala', 17: 'Ladakh', 18: 'Lakshadweep', 19: 'Madhya Pradesh',
    20: 'Maharashtra', 21: 'Manipur', 22: 'Meghalaya', 23: 'Mizoram', 24: 'Nagaland',
    25: 'Odisha', 26: 'Puducherry', 27: 'Punjab', 28: 'Rajasthan', 29: 'Sikkim',
    30: 'Tamil Nadu', 31: 'Telangana', 32: 'Tripura', 33: 'Uttar Pradesh', 34: 'Uttarakhand', 35: 'West Bengal'
}

STATE_NAMES = {v: k for k, v in STATE_CODES.items()}

def get_earthquake_category(magnitude):
    """Get earthquake magnitude category information"""
    if magnitude < 2.0:
        return {'category': 'Micro', 'range': '< 2.0', 'description': 'Not felt by people', 'emoji': '🟢'}
    elif magnitude < 3.0:
        return {'category': 'Minor', 'range': '2.0-2.9', 'description': 'Felt slightly by some people', 'emoji': '🟡'}
    elif magnitude < 4.0:
        return {'category': 'Light', 'range': '3.0-3.9', 'description': 'Felt by many people', 'emoji': '🟠'}
    elif magnitude < 5.0:
        return {'category': 'Moderate', 'range': '4.0-4.9', 'description': 'Felt by most; damage to poorly constructed buildings', 'emoji': '🔶'}
    elif magnitude < 6.0:
        return {'category': 'Strong', 'range': '5.0-5.9', 'description': 'Damage to well-designed buildings', 'emoji': '🔴'}
    elif magnitude < 7.0:
        return {'category': 'Major', 'range': '6.0-6.9', 'description': 'Serious damage over large areas', 'emoji': '🟣'}
    elif magnitude < 8.0:
        return {'category': 'Great', 'range': '7.0-7.9', 'description': 'Major damage over very large areas', 'emoji': '⚫'}
    else:
        return {'category': 'Epic', 'range': '8.0+', 'description': 'Total destruction over vast areas', 'emoji': '💀'}

def get_flood_category(prediction):
    """Get flood risk category information"""
    categories = {
        0: {'risk_level': 'Low Risk', 'emoji': '🟢', 'description': 'Minimal flood risk expected', 'action': 'Continue normal activities'},
        1: {'risk_level': 'Medium Risk', 'emoji': '🟡', 'description': 'Moderate flood risk possible', 'action': 'Stay alert and monitor weather'},
        2: {'risk_level': 'High Risk', 'emoji': '🟠', 'description': 'High flood risk likely', 'action': 'Prepare for possible evacuation'},
        3: {'risk_level': 'Extreme Risk', 'emoji': '🔴', 'description': 'Extreme flood risk imminent', 'action': 'EVACUATE immediately!'}
    }
    return categories.get(prediction, {'risk_level': 'Unknown', 'emoji': '⚪', 'description': 'Unknown risk level', 'action': 'Monitor conditions'})

def get_tsunami_risk_category(tsunami_prediction):
    """Get tsunami risk category information"""
    categories = {
        0: {'risk_level': 'No Tsunami Risk', 'emoji': '🟢', 'description': 'Low probability of tsunami generation', 'action': 'Continue normal activities'},
        1: {'risk_level': 'Tsunami Risk Detected', 'emoji': '🔴', 'description': 'High probability of tsunami generation', 'action': 'EVACUATE coastal areas immediately!'}
    }
    return categories.get(tsunami_prediction, {'risk_level': 'Unknown', 'emoji': '⚪', 'description': 'Unable to determine tsunami risk', 'action': 'Monitor official warnings'})

def get_hurricane_category(status_prediction):
    """Get hurricane category information"""
    # Clean the status prediction (remove whitespace)
    status_clean = str(status_prediction).strip()
    
    categories = {
        'TD': {'name': 'Tropical Depression', 'description': 'Weak cyclone, wind < 34 knots', 'risk_level': 'Low', 'emoji': '🟡'},
        'TS': {'name': 'Tropical Storm', 'description': 'Moderate storm, wind 34-63 knots', 'risk_level': 'Moderate', 'emoji': '🟠'},
        'HU': {'name': 'Hurricane', 'description': 'Strong hurricane, wind ≥ 64 knots', 'risk_level': 'High', 'emoji': '🔴'},
        'EX': {'name': 'Extratropical Cyclone', 'description': 'Post-tropical cyclone', 'risk_level': 'Variable', 'emoji': '🟣'},
        'ET': {'name': 'Extratropical Transition', 'description': 'Transitioning to extratropical', 'risk_level': 'Moderate', 'emoji': '🟣'},
        'SD': {'name': 'Subtropical Depression', 'description': 'Subtropical low pressure', 'risk_level': 'Low', 'emoji': '🟡'},
        'SS': {'name': 'Subtropical Storm', 'description': 'Subtropical storm system', 'risk_level': 'Moderate', 'emoji': '🟠'},
        'LO': {'name': 'Low Pressure System', 'description': 'Weak low pressure area', 'risk_level': 'Minimal', 'emoji': '🟢'},
        'DB': {'name': 'Disturbance', 'description': 'Weather disturbance', 'risk_level': 'Minimal', 'emoji': '🟢'},
        'ST': {'name': 'Subtropical', 'description': 'Subtropical system', 'risk_level': 'Moderate', 'emoji': '🟠'},
        'PT': {'name': 'Post-Tropical', 'description': 'Post-tropical cyclone', 'risk_level': 'Low', 'emoji': '�'}
    }
    
    return categories.get(status_clean, {
        'name': f'Unknown Status ({status_clean})', 
        'description': 'Unrecognized storm classification', 
        'risk_level': 'Unknown', 
        'emoji': '⚪'
    })

@app.route('/')
def home():
    """Serve the main UI page"""
    return render_template('index.html')

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get list of available models and their input parameters"""
    models = {
        'earthquake': {
            'name': 'Earthquake Prediction',
            'description': 'Predict earthquake type based on seismic parameters',
            'inputs': {
                'magnitude': {'type': 'float', 'description': 'Earthquake magnitude', 'example': 6.5},
                'cdi': {'type': 'float', 'description': 'Community Decimal Intensity (0-10)', 'example': 7.0},
                'mmi': {'type': 'float', 'description': 'Modified Mercalli Intensity (1-10)', 'example': 8.0},
                'tsunami': {'type': 'int', 'description': 'Tsunami flag (0 or 1)', 'example': 0},
                'depth': {'type': 'float', 'description': 'Earthquake depth (km)', 'example': 15.0},
                'latitude': {'type': 'float', 'description': 'Latitude', 'example': 35.0},
                'longitude': {'type': 'float', 'description': 'Longitude', 'example': 140.0}
            }
        },
        'flood': {
            'name': 'Flood Risk Prediction',
            'description': 'Predict flood risk based on location and rainfall',
            'inputs': {
                'state': {'type': 'string', 'description': 'Indian state name or code (0-35)', 'example': 'Kerala'},
                'rainfall': {'type': 'float', 'description': 'Rainfall amount (mm)', 'example': 250.0}
            }
        },
        'tsunami': {
            'name': 'Tsunami Risk Prediction',
            'description': 'Predict tsunami risk from earthquake parameters',
            'inputs': {
                'magnitude': {'type': 'float', 'description': 'Earthquake magnitude', 'example': 7.5},
                'cdi': {'type': 'float', 'description': 'Community Decimal Intensity', 'example': 8.0},
                'mmi': {'type': 'float', 'description': 'Modified Mercalli Intensity', 'example': 8.5},
                'sig': {'type': 'float', 'description': 'Significance measure', 'example': 1500},
                'nst': {'type': 'float', 'description': 'Number of stations', 'example': 100},
                'dmin': {'type': 'float', 'description': 'Minimum distance (km)', 'example': 2.0},
                'gap': {'type': 'float', 'description': 'Gap between stations (degrees)', 'example': 60},
                'depth': {'type': 'float', 'description': 'Earthquake depth (km)', 'example': 10.0},
                'magType': {'type': 'string', 'description': 'Magnitude type (mw/others)', 'example': 'mw'}
            }
        },
        'hurricane': {
            'name': 'Hurricane Status Prediction',
            'description': 'Predict hurricane status from meteorological data',
            'inputs': {
                'lat': {'type': 'float', 'description': 'Latitude', 'example': 25.5},
                'lon': {'type': 'float', 'description': 'Longitude', 'example': -80.2},
                'wind_kt': {'type': 'float', 'description': 'Maximum wind speed (knots)', 'example': 85},
                'pres': {'type': 'float', 'description': 'Minimum pressure (mb)', 'example': 975},
                'month': {'type': 'int', 'description': 'Month (1-12, optional)', 'example': 9},
                'year': {'type': 'int', 'description': 'Year (optional)', 'example': 2023}
            }
        }
    }
    return jsonify(models)

@app.route('/api/predict/earthquake', methods=['POST'])
def predict_earthquake():
    """Predict earthquake type"""
    try:
        data = request.json
        required_params = ['magnitude', 'cdi', 'mmi', 'tsunami', 'depth', 'latitude', 'longitude']
        
        # Validate input
        for param in required_params:
            if param not in data:
                return jsonify({'error': f'Missing parameter: {param}'}), 400
        
        # Load model
        model = joblib.load(MODEL_PATHS['earthquake'])
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'magnitude': [float(data['magnitude'])],
            'cdi': [float(data['cdi'])],
            'mmi': [float(data['mmi'])],
            'tsunami': [int(data['tsunami'])],
            'depth': [float(data['depth'])],
            'latitude': [float(data['latitude'])],
            'longitude': [float(data['longitude'])]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Get magnitude category
        magnitude_category = get_earthquake_category(float(data['magnitude']))
        
        result = {
            'model': 'earthquake',
            'predicted_type': int(prediction),
            'probabilities': probabilities.tolist(),
            'confidence': float(max(probabilities)),
            'magnitude_category': magnitude_category,
            'inputs': data
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/flood', methods=['POST'])
def predict_flood():
    """Predict flood risk"""
    try:
        data = request.json
        required_params = ['state', 'rainfall']
        
        # Validate input
        for param in required_params:
            if param not in data:
                return jsonify({'error': f'Missing parameter: {param}'}), 400
        
        state_input = data['state']
        rainfall = float(data['rainfall'])
        
        # Handle state input (name or code)
        if isinstance(state_input, str):
            if state_input in STATE_NAMES:
                state_code = STATE_NAMES[state_input]
                state_name = state_input
            else:
                return jsonify({'error': f'State "{state_input}" not found'}), 400
        else:
            state_code = int(state_input)
            if state_code in STATE_CODES:
                state_name = STATE_CODES[state_code]
            else:
                return jsonify({'error': f'State code "{state_code}" not valid. Use codes 0-35.'}), 400
        
        # Load model
        model = joblib.load(MODEL_PATHS['flood'])
        
        # Prepare input data
        input_data = np.array([[state_code, rainfall]])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Get flood category
        flood_category = get_flood_category(prediction)
        
        result = {
            'model': 'flood',
            'state_name': state_name,
            'state_code': state_code,
            'rainfall_mm': rainfall,
            'prediction': int(prediction),
            'flood_category': flood_category,
            'probabilities': probabilities.tolist(),
            'confidence': float(max(probabilities)),
            'inputs': data
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/tsunami', methods=['POST'])
def predict_tsunami():
    """Predict tsunami risk"""
    try:
        data = request.json
        print(f"[TSUNAMI] Received data: {data}")
        
        required_params = ['magnitude', 'cdi', 'mmi', 'sig', 'nst', 'dmin', 'gap', 'depth', 'magType']
        
        # Validate input
        for param in required_params:
            if param not in data:
                return jsonify({'error': f'Missing parameter: {param}'}), 400
        
        # Load model
        model = joblib.load(MODEL_PATHS['tsunami'])
        
        # Convert and validate all numerical inputs
        try:
            magnitude_val = float(data['magnitude'])
            cdi_val = float(data['cdi'])
            mmi_val = float(data['mmi'])
            sig_val = float(data['sig'])
            nst_val = float(data['nst'])
            dmin_val = float(data['dmin'])
            gap_val = float(data['gap'])
            depth_val = float(data['depth'])
        except (ValueError, TypeError) as e:
            return jsonify({'error': f'Invalid numerical input: {str(e)}'}), 400
        
        # Check for negative values and replace with 0.01 to avoid log issues
        magnitude_val = max(magnitude_val, 0.01)
        cdi_val = max(cdi_val, 0.01)
        mmi_val = max(mmi_val, 0.01)
        sig_val = max(sig_val, 0.01)
        nst_val = max(nst_val, 0.01)
        dmin_val = max(dmin_val, 0.01)
        gap_val = max(gap_val, 0.01)
        depth_val = max(depth_val, 0.01)
        
        # Apply log transformation to numerical features (as done in original notebook)
        magnitude_log = float(np.log1p(magnitude_val))
        cdi_log = float(np.log1p(cdi_val))
        mmi_log = float(np.log1p(mmi_val))
        sig_log = float(np.log1p(sig_val))
        nst_log = float(np.log1p(nst_val))
        dmin_log = float(np.log1p(dmin_val))
        gap_log = float(np.log1p(gap_val))
        depth_log = float(np.log1p(depth_val))
        
        # Handle magType - map to valid categories that the model actually knows
        # Model ONLY knows: ['mww', 'mwb', 'mwc', 'others']
        magtype_input = str(data['magType']).lower().strip()
        print(f"[TSUNAMI] Original magType input: '{magtype_input}'")
        
        # Map user input to categories the model actually accepts
        magtype_mapping = {
            'mww': 'mww',      # Keep as is
            'mwb': 'mwb',      # Keep as is  
            'mwc': 'mwc',      # Keep as is
            'others': 'others', # Keep as is
            # Map all other types to the closest equivalent or 'others'
            'mw': 'mww',       # Moment magnitude -> body wave moment magnitude
            'mb': 'mwb',       # Body wave -> body wave moment magnitude  
            'ml': 'others',    # Local magnitude -> others
            'ms': 'others',    # Surface wave -> others
            'md': 'others',    # Duration magnitude -> others
            'mi': 'others',    # Mi -> others
            'unknown': 'others' # Unknown -> others
        }
        
        # Use mapped value or default to 'others' if not found
        magtype_str = magtype_mapping.get(magtype_input, 'others')
        print(f"[TSUNAMI] Mapped magType: '{magtype_str}'")
        
        # Create input DataFrame with EXACT column names and order as expected by model
        # Order: ['magnitude', 'cdi', 'mmi', 'sig', 'nst', 'dmin', 'gap', 'magType', 'depth']
        input_data = pd.DataFrame({
            'magnitude': [magnitude_log],
            'cdi': [cdi_log], 
            'mmi': [mmi_log],
            'sig': [sig_log],
            'nst': [nst_log],
            'dmin': [dmin_log],
            'gap': [gap_log],
            'magType': [magtype_str],  # Keep as string for OneHotEncoder
            'depth': [depth_log]  # Note: depth comes AFTER magType
        })
        
        print(f"[TSUNAMI] Input DataFrame shape: {input_data.shape}")
        print(f"[TSUNAMI] Input DataFrame columns: {list(input_data.columns)}")
        print(f"[TSUNAMI] Input DataFrame:\n{input_data}")
        
        # Make prediction
        print("[TSUNAMI] Making prediction...")
        prediction = model.predict(input_data)[0]
        print(f"[TSUNAMI] Prediction result: {prediction}")
        
        probabilities = model.predict_proba(input_data)[0]
        print(f"[TSUNAMI] Probabilities: {probabilities}")
        
        # Get risk category
        risk_category = get_tsunami_risk_category(int(prediction))
        
        result = {
            'model': 'tsunami',
            'prediction': int(prediction),
            'risk_category': risk_category,
            'probabilities': probabilities.tolist(),
            'confidence': float(max(probabilities)),
            'inputs': data
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"[TSUNAMI] Error occurred: {str(e)}")
        import traceback
        print(f"[TSUNAMI] Full traceback: {traceback.format_exc()}")
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/api/predict/hurricane', methods=['POST'])
def predict_hurricane():
    """Predict hurricane status"""
    try:
        data = request.json
        print(f"[HURRICANE] Received data: {data}")
        
        # Required parameters based on original model training
        required_params = ['lat', 'lon', 'wind_kt', 'pres']
        
        # Validate input
        for param in required_params:
            if param not in data:
                return jsonify({'error': f'Missing parameter: {param}'}), 400
        
        # Load model
        model = joblib.load(MODEL_PATHS['hurricane'])
        
        # Extract input values
        lat = float(data['lat'])
        lon = float(data['lon'])
        wind_kt = float(data['wind_kt'])
        pres = float(data['pres'])
        
        # Determine hemisphere (N/S for latitude, E/W for longitude)
        lat_hemisphere = 1 if lat >= 0 else 0  # 1 for North, 0 for South
        lon_hemisphere = 1 if lon >= 0 else 0  # 1 for East, 0 for West
        
        # Set default values for wind quadrants based on wind speed
        # These represent wind radii in nautical miles for different quadrants
        # Adjust defaults based on the actual wind speed to be more realistic
        if wind_kt < 35:  # Tropical Depression
            low_wind_ne = data.get('low_wind_ne', 0)
            low_wind_se = data.get('low_wind_se', 0) 
            low_wind_sw = data.get('low_wind_sw', 0)
            low_wind_nw = data.get('low_wind_nw', 0)
            moderate_wind_ne = data.get('moderate_wind_ne', 0)
            moderate_wind_se = data.get('moderate_wind_se', 0)
            moderate_wind_sw = data.get('moderate_wind_sw', 0)
            moderate_wind_nw = data.get('moderate_wind_nw', 0)
            high_wind_ne = data.get('high_wind_ne', 0)
            high_wind_se = data.get('high_wind_se', 0)
            high_wind_sw = data.get('high_wind_sw', 0)
            high_wind_nw = data.get('high_wind_nw', 0)
        elif wind_kt < 64:  # Tropical Storm
            low_wind_ne = data.get('low_wind_ne', int(wind_kt * 1.2))
            low_wind_se = data.get('low_wind_se', int(wind_kt * 1.0)) 
            low_wind_sw = data.get('low_wind_sw', int(wind_kt * 0.8))
            low_wind_nw = data.get('low_wind_nw', int(wind_kt * 1.1))
            moderate_wind_ne = data.get('moderate_wind_ne', 0)
            moderate_wind_se = data.get('moderate_wind_se', 0)
            moderate_wind_sw = data.get('moderate_wind_sw', 0)
            moderate_wind_nw = data.get('moderate_wind_nw', 0)
            high_wind_ne = data.get('high_wind_ne', 0)
            high_wind_se = data.get('high_wind_se', 0)
            high_wind_sw = data.get('high_wind_sw', 0)
            high_wind_nw = data.get('high_wind_nw', 0)
        else:  # Hurricane
            low_wind_ne = data.get('low_wind_ne', int(wind_kt * 1.5))
            low_wind_se = data.get('low_wind_se', int(wind_kt * 1.2)) 
            low_wind_sw = data.get('low_wind_sw', int(wind_kt * 1.0))
            low_wind_nw = data.get('low_wind_nw', int(wind_kt * 1.3))
            moderate_wind_ne = data.get('moderate_wind_ne', int(wind_kt * 0.8))
            moderate_wind_se = data.get('moderate_wind_se', int(wind_kt * 0.6))
            moderate_wind_sw = data.get('moderate_wind_sw', int(wind_kt * 0.5))
            moderate_wind_nw = data.get('moderate_wind_nw', int(wind_kt * 0.7))
            high_wind_ne = data.get('high_wind_ne', int(wind_kt * 0.4))
            high_wind_se = data.get('high_wind_se', int(wind_kt * 0.3))
            high_wind_sw = data.get('high_wind_sw', int(wind_kt * 0.2))
            high_wind_nw = data.get('high_wind_nw', int(wind_kt * 0.35))
        
        # Extract month and year (use current date if not provided)
        import datetime
        current_date = datetime.datetime.now()
        month = data.get('month', current_date.month)
        year = data.get('year', current_date.year)
        
        # Load the feature names that the model expects
        try:
            feature_names = joblib.load('hurricanePrediction/hurricane_model_features.joblib')
            print(f"[HURRICANE] Loaded feature names: {feature_names}")
        except:
            # Fallback feature names if file not found
            feature_names = ['Latitude', 'Latitude_Hemisphere', 'Longitude', 'Longitude_Hemisphere', 
                           'Maximum Wind', 'Minimum Pressure', 'Low Wind NE', 'Low Wind SE', 'Low Wind SW', 'Low Wind NW', 
                           'Moderate Wind NE', 'Moderate Wind SE', 'Moderate Wind SW', 'Moderate Wind NW', 
                           'High Wind NE', 'High Wind SE', 'High Wind SW', 'High Wind NW', 'Month', 'Year']
        
        # Create DataFrame with exact feature names expected by the model
        feature_data = {
            feature_names[0]: lat,                    # Latitude
            feature_names[1]: lat_hemisphere,         # Latitude_Hemisphere 
            feature_names[2]: lon,                    # Longitude
            feature_names[3]: lon_hemisphere,         # Longitude_Hemisphere
            feature_names[4]: wind_kt,               # Maximum Wind
            feature_names[5]: pres,                  # Minimum Pressure
            feature_names[6]: low_wind_ne,           # Low Wind NE
            feature_names[7]: low_wind_se,           # Low Wind SE
            feature_names[8]: low_wind_sw,           # Low Wind SW
            feature_names[9]: low_wind_nw,           # Low Wind NW
            feature_names[10]: moderate_wind_ne,     # Moderate Wind NE
            feature_names[11]: moderate_wind_se,     # Moderate Wind SE
            feature_names[12]: moderate_wind_sw,     # Moderate Wind SW
            feature_names[13]: moderate_wind_nw,     # Moderate Wind NW
            feature_names[14]: high_wind_ne,         # High Wind NE
            feature_names[15]: high_wind_se,         # High Wind SE
            feature_names[16]: high_wind_sw,         # High Wind SW
            feature_names[17]: high_wind_nw,         # High Wind NW
            feature_names[18]: month,                # Month
            feature_names[19]: year                  # Year
        }
        
        features_df = pd.DataFrame([feature_data])
        
        print(f"[HURRICANE] Feature DataFrame shape: {features_df.shape}")
        print(f"[HURRICANE] Feature DataFrame columns: {list(features_df.columns)}")
        print(f"[HURRICANE] Feature values: {features_df.iloc[0].values}")
        
        # Make prediction
        prediction = model.predict(features_df)[0]
        probabilities = model.predict_proba(features_df)[0]
        
        print(f"[HURRICANE] Prediction: {prediction}")
        print(f"[HURRICANE] Probabilities: {probabilities}")
        
        # Get category details
        category = get_hurricane_category(prediction)
        
        result = {
            'model': 'hurricane',
            'predicted_status': prediction,
            'category': category,
            'probabilities': probabilities.tolist(),
            'confidence': float(max(probabilities)),
            'inputs': data
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"[HURRICANE] Error occurred: {str(e)}")
        import traceback
        print(f"[HURRICANE] Full traceback: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    if not os.path.exists('templates'):
        os.makedirs('templates')
    
    app.run(debug=False, host='0.0.0.0', port=5000)
