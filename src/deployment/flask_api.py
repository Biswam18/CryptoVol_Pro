"""
Flask API for Cryptocurrency Volatility Prediction
Provides RESTful API endpoints for model predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
import sys
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.preprocessor import CryptoDataPreprocessor
from feature_engineering.feature_engineer import CryptoFeatureEngineer

app = Flask(__name__)
CORS(app)

class CryptoVolatilityAPI:
    """API class for cryptocurrency volatility prediction"""
    
    def __init__(self):
        """Initialize the API"""
        self.models = {}
        self.preprocessor = CryptoDataPreprocessor()
        self.feature_engineer = CryptoFeatureEngineer()
        self.model_scores = {}
        self.load_models()
    
    def load_models(self):
        """Load trained models"""
        try:
            model_path = 'models/'
            if os.path.exists(model_path):
                # Load traditional ML models
                for model_name in ['RandomForest', 'XGBoost', 'GradientBoosting', 
                                  'LinearRegression', 'Ridge', 'Lasso', 'SVR']:
                    model_file = f'{model_path}{model_name}_model.pkl'
                    if os.path.exists(model_file):
                        self.models[model_name] = joblib.load(model_file)
                
                # Load LSTM model if exists
                lstm_file = f'{model_path}LSTM_model.h5'
                if os.path.exists(lstm_file):
                    from tensorflow.keras.models import load_model
                    self.models['LSTM'] = load_model(lstm_file)
                
                # Load model scores
                scores_file = f'{model_path}model_scores.pkl'
                if os.path.exists(scores_file):
                    self.model_scores = joblib.load(scores_file)
                
                print(f"✅ Loaded {len(self.models)} models successfully")
            else:
                print("⚠️ No models found. Please train models first.")
        except Exception as e:
            print(f"❌ Error loading models: {e}")
    
    def prepare_features(self, data):
        """Prepare features for prediction"""
        try:
            # Convert to DataFrame if needed
            if isinstance(data, dict):
                data = pd.DataFrame([data])
            
            # Ensure date column is datetime
            if 'date' in data.columns:
                data['date'] = pd.to_datetime(data['date'])
            
            # Engineer features
            engineered_data = self.feature_engineer.engineer_all_features(data)
            
            # Get feature columns (exclude date, symbol, volatility)
            feature_columns = [col for col in engineered_data.columns 
                             if col not in ['date', 'symbol', 'volatility']]
            
            # Return feature matrix
            return engineered_data[feature_columns].values
            
        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            return None
    
    def predict_volatility(self, data, model_name='XGBoost'):
        """Make volatility prediction"""
        try:
            if model_name not in self.models:
                return None, f"Model {model_name} not found"
            
            # Prepare features
            X = self.prepare_features(data)
            if X is None:
                return None, "Error preparing features"
            
            # Make prediction
            model = self.models[model_name]
            
            if model_name == 'LSTM':
                # Reshape for LSTM (samples, timesteps, features)
                X_reshaped = X.reshape(1, 1, X.shape[1])
                prediction = model.predict(X_reshaped)[0][0]
            else:
                prediction = model.predict(X)[0]
            
            return prediction, None
            
        except Exception as e:
            return None, str(e)

# Initialize API
api = CryptoVolatilityAPI()

@app.route('/')
def home():
    """Home endpoint"""
    return jsonify({
        'message': 'Cryptocurrency Volatility Prediction API',
        'version': '1.0.0',
        'endpoints': {
            '/predict': 'Single prediction endpoint',
            '/batch_predict': 'Batch prediction endpoint',
            '/models': 'Available models information',
            '/performance': 'Model performance metrics',
            '/health': 'Health check endpoint'
        }
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': len(api.models),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/models')
def get_models():
    """Get available models information"""
    models_info = {}
    for model_name in api.models.keys():
        models_info[model_name] = {
            'type': 'LSTM' if model_name == 'LSTM' else 'ML',
            'loaded': True
        }
    
    return jsonify({
        'available_models': list(api.models.keys()),
        'models_info': models_info,
        'total_models': len(api.models)
    })

@app.route('/performance')
def get_performance():
    """Get model performance metrics"""
    if not api.model_scores:
        return jsonify({
            'error': 'No performance data available. Please train models first.'
        }), 404
    
    # Convert to serializable format
    performance_data = {}
    for model_name, scores in api.model_scores.items():
        performance_data[model_name] = {
            'r2': float(scores['r2']),
            'rmse': float(scores['rmse']),
            'mae': float(scores['mae'])
        }
    
    return jsonify({
        'performance_metrics': performance_data,
        'best_model': max(api.model_scores.items(), key=lambda x: x[1]['r2'])[0]
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Single prediction endpoint"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate required fields
        required_fields = ['open', 'high', 'low', 'close', 'volume', 'market_cap']
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {missing_fields}'
            }), 400
        
        # Get model name (default to XGBoost)
        model_name = data.get('model', 'XGBoost')
        
        # Add default values for optional fields
        if 'date' not in data:
            data['date'] = datetime.now().strftime('%Y-%m-%d')
        if 'symbol' not in data:
            data['symbol'] = 'UNKNOWN'
        
        # Make prediction
        prediction, error = api.predict_volatility(data, model_name)
        
        if error:
            return jsonify({'error': error}), 500
        
        # Prepare response
        response = {
            'prediction': float(prediction),
            'model_used': model_name,
            'timestamp': datetime.now().isoformat(),
            'input_data': data
        }
        
        # Add volatility level classification
        if prediction < 0.2:
            response['volatility_level'] = 'Low'
        elif prediction < 0.5:
            response['volatility_level'] = 'Medium'
        else:
            response['volatility_level'] = 'High'
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'No data provided'}), 400
        
        batch_data = data['data']
        model_name = data.get('model', 'XGBoost')
        
        if not isinstance(batch_data, list):
            return jsonify({'error': 'Data must be a list of records'}), 400
        
        # Validate each record
        required_fields = ['open', 'high', 'low', 'close', 'volume', 'market_cap']
        for i, record in enumerate(batch_data):
            missing_fields = [field for field in required_fields if field not in record]
            if missing_fields:
                return jsonify({
                    'error': f'Record {i}: Missing required fields: {missing_fields}'
                }), 400
        
        # Make predictions
        predictions = []
        for i, record in enumerate(batch_data):
            # Add default values
            if 'date' not in record:
                record['date'] = datetime.now().strftime('%Y-%m-%d')
            if 'symbol' not in record:
                record['symbol'] = f'CRYPTO_{i}'
            
            prediction, error = api.predict_volatility(record, model_name)
            
            if error:
                return jsonify({
                    'error': f'Error predicting record {i}: {error}'
                }), 500
            
            # Classify volatility level
            if prediction < 0.2:
                level = 'Low'
            elif prediction < 0.5:
                level = 'Medium'
            else:
                level = 'High'
            
            predictions.append({
                'record_index': i,
                'symbol': record.get('symbol', f'CRYPTO_{i}'),
                'prediction': float(prediction),
                'volatility_level': level
            })
        
        # Prepare response
        response = {
            'predictions': predictions,
            'model_used': model_name,
            'total_predictions': len(predictions),
            'timestamp': datetime.now().isoformat()
        }
        
        # Add summary statistics
        pred_values = [p['prediction'] for p in predictions]
        response['summary'] = {
            'mean_prediction': float(np.mean(pred_values)),
            'std_prediction': float(np.std(pred_values)),
            'min_prediction': float(np.min(pred_values)),
            'max_prediction': float(np.max(pred_values)),
            'low_volatility_count': sum(1 for p in predictions if p['volatility_level'] == 'Low'),
            'medium_volatility_count': sum(1 for p in predictions if p['volatility_level'] == 'Medium'),
            'high_volatility_count': sum(1 for p in predictions if p['volatility_level'] == 'High')
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_sample', methods=['GET'])
def predict_sample():
    """Sample prediction endpoint for testing"""
    # Sample data for testing
    sample_data = {
        'date': '2023-12-01',
        'symbol': 'BTC',
        'open': 45000.0,
        'high': 46000.0,
        'low': 44000.0,
        'close': 45500.0,
        'volume': 2500000000,
        'market_cap': 850000000000
    }
    
    # Make prediction
    prediction, error = api.predict_volatility(sample_data, 'XGBoost')
    
    if error:
        return jsonify({'error': error}), 500
    
    return jsonify({
        'sample_prediction': {
            'input_data': sample_data,
            'prediction': float(prediction),
            'model_used': 'XGBoost',
            'timestamp': datetime.now().isoformat()
        }
    })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting Cryptocurrency Volatility Prediction API")
    print("=" * 60)
    print(f"Models loaded: {len(api.models)}")
    print(f"Available models: {list(api.models.keys())}")
    print("=" * 60)
    
    # Run the Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
