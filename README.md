# 🌪️ Natural Disaster Prediction System

## 📋 Overview

A comprehensive AI-powered system for predicting natural disasters using machine learning models. The system provides real-time predictions for earthquakes, floods, tsunamis, and hurricanes through an intuitive web interface.

## 🚀 Features

- **🌍 Earthquake Prediction** - Classify earthquake types based on seismic parameters
- **🌊 Flood Risk Assessment** - Assess flood probability from environmental factors
- **🌊 Tsunami Detection** - Predict tsunami risk from earthquake data
- **🌀 Hurricane Classification** - Classify storm intensity and type

## 🏗️ Architecture

- **Backend**: Flask REST API with machine learning models
- **Frontend**: Responsive HTML/CSS/JavaScript interface
- **Models**: Pre-trained scikit-learn models (RandomForest, LogisticRegression, DecisionTree, Pipeline)
- **Data Processing**: Pandas, NumPy for feature engineering

## 📁 Project Structure

```
final/
├── api.py                   # Main Flask application
├── templates/
│   └── index.html          # Web interface
├── models/                 # Pre-trained ML models
│   ├── earthquake_model.pkl
│   ├── flood_prediction_model.joblib
│   ├── tsunami_model.pkl
│   └── hurricane_prediction_model.joblib
├── EarthQuakeDetction/     # Training data & notebooks
├── floodPrediction/
├── hurricanePrediction/
├── TsunamiDetection/
└── README.md
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- pip (Python package installer)

### Installation
1. **Clone/Download the project**
2. **Install dependencies**:
   ```bash
   pip install flask flask-cors pandas numpy scikit-learn joblib requests
   ```

### Running the Application
1. **Start the server**:
   ```bash
   python api.py
   ```
2. **Open browser** and navigate to:
   ```
   http://127.0.0.1:5000
   ```

## 🎯 Usage

### Web Interface
1. **Select a disaster type** from the main dashboard
2. **Fill in the required parameters** (each model has different inputs)
3. **Click "Use Example"** for sample data
4. **Submit prediction** to get results with confidence scores

### API Endpoints
- `GET /` - Main web interface
- `GET /api/models` - List available models and parameters
- `POST /api/predict/earthquake` - Earthquake prediction
- `POST /api/predict/flood` - Flood risk assessment
- `POST /api/predict/tsunami` - Tsunami detection
- `POST /api/predict/hurricane` - Hurricane classification

### Example API Usage
```python
import requests

# Hurricane prediction
data = {
    "lat": 25.5,
    "lon": -80.2,
    "wind_kt": 85,
    "pres": 975
}

response = requests.post('http://127.0.0.1:5000/api/predict/hurricane', json=data)
result = response.json()
print(f"Prediction: {result['predicted_status']}")
print(f"Category: {result['category']['name']}")
```

## 📊 Model Information

### 🌍 Earthquake Model
- **Input**: magnitude, cdi, mmi, tsunami, depth, latitude, longitude
- **Output**: Earthquake type classification
- **Model**: RandomForest Classifier

### 🌊 Flood Model
- **Input**: state/location, rainfall amount
- **Output**: Flood risk level (Low/Moderate/High)
- **Model**: Logistic Regression

### 🌊 Tsunami Model
- **Input**: magnitude, cdi, mmi, sig, nst, dmin, gap, magType, depth
- **Output**: Tsunami risk (No Tsunami/Tsunami Likely)
- **Model**: Pipeline with feature scaling and encoding

### 🌀 Hurricane Model
- **Input**: lat, lon, wind_kt, pres (+ optional month/year)
- **Output**: Storm classification (TD/TS/HU/LO/etc.)
- **Model**: Decision Tree Classifier with 20 engineered features

## 🔧 Technical Details

- **Framework**: Flask 2.x
- **ML Library**: scikit-learn 1.7.x
- **Data Processing**: pandas, numpy
- **Frontend**: Vanilla JavaScript with modern CSS
- **CORS**: Enabled for cross-origin requests
- **Error Handling**: Comprehensive validation and error responses

## 🌐 Production Deployment

For production deployment:

1. **Use a production WSGI server**:
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 api:app
   ```

2. **Configure environment variables**:
   ```bash
   export FLASK_ENV=production
   export FLASK_DEBUG=False
   ```

3. **Set up reverse proxy** (nginx/Apache) for static file serving

4. **Enable HTTPS** for secure communications

## 🚨 Important Notes

- Models are trained on specific datasets and may need retraining for different regions
- Input validation is implemented but additional sanitization may be needed for production
- Consider rate limiting and authentication for production deployment
- Models were trained with scikit-learn 1.7.2, using 1.7.1 may show version warnings

## 📈 Performance

- **Response Time**: ~100-500ms per prediction
- **Concurrent Users**: Depends on deployment configuration
- **Model Size**: ~1-10MB per model file
- **Memory Usage**: ~50-100MB base + model loading

## 🤝 Contributing

To extend the system:
1. Add new models to the `models/` directory
2. Create corresponding prediction endpoints in `api.py`
3. Update the web interface in `templates/index.html`
4. Follow the existing pattern for consistency

## 📄 License

This project is for educational and research purposes. Please ensure compliance with data usage policies when deploying in production.

---

🌟 **Ready for production deployment!** 🌟