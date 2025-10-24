"""
Main Pipeline for Cryptocurrency Volatility Prediction
Orchestrates the complete workflow from data generation to model deployment
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append('src')

from data_processing.data_generator import generate_crypto_data, save_data_to_csv
from data_processing.preprocessor import CryptoDataPreprocessor
from feature_engineering.feature_engineer import CryptoFeatureEngineer
from models.model_trainer import CryptoModelTrainer
from evaluation.model_evaluator import CryptoModelEvaluator

class CryptoVolatilityPipeline:
    """Main pipeline class for cryptocurrency volatility prediction"""
    
    def __init__(self, config=None):
        """
        Initialize the pipeline
        
        Args:
            config (dict): Configuration dictionary
        """
        self.config = config or self.get_default_config()
        self.preprocessor = CryptoDataPreprocessor()
        self.feature_engineer = CryptoFeatureEngineer()
        self.model_trainer = CryptoModelTrainer()
        self.evaluator = CryptoModelEvaluator()
        
        # Create necessary directories
        self.create_directories()
    
    def get_default_config(self):
        """Get default configuration"""
        return {
            'data': {
                'start_date': '2020-01-01',
                'end_date': '2023-12-31',
                'num_cryptos': 50
            },
            'preprocessing': {
                'scaler_type': 'standard',
                'outlier_method': 'iqr',
                'outlier_threshold': 1.5
            },
            'feature_engineering': {
                'include_lstm': True,
                'sequence_length': 30
            },
            'model_training': {
                'test_size': 0.2,
                'random_state': 42,
                'include_lstm': False  # Set to False for faster execution
            },
            'evaluation': {
                'save_plots': True,
                'save_reports': True
            }
        }
    
    def create_directories(self):
        """Create necessary directories"""
        directories = ['data', 'models', 'reports', 'notebooks', 'docs']
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def step1_generate_data(self):
        """Step 1: Generate synthetic cryptocurrency data"""
        print("=" * 60)
        print("STEP 1: GENERATING CRYPTOCURRENCY DATA")
        print("=" * 60)
        
        try:
            # Generate data
            crypto_data = generate_crypto_data(
                start_date=self.config['data']['start_date'],
                end_date=self.config['data']['end_date'],
                num_cryptos=self.config['data']['num_cryptos']
            )
            
            # Save raw data
            save_data_to_csv(crypto_data, 'crypto_data.csv')
            
            print("✅ Data generation completed successfully!")
            return crypto_data
            
        except Exception as e:
            print(f"❌ Error in data generation: {e}")
            return None
    
    def step2_preprocess_data(self, data=None):
        """Step 2: Preprocess the data"""
        print("=" * 60)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 60)
        
        try:
            # Load data if not provided
            if data is None:
                data = self.preprocessor.load_data('data/crypto_data.csv')
                if data is None:
                    raise Exception("Failed to load data")
            
            # Handle missing values
            data = self.preprocessor.handle_missing_values(data)
            
            # Remove outliers
            data = self.preprocessor.remove_outliers(
                data, 
                method=self.config['preprocessing']['outlier_method'],
                threshold=self.config['preprocessing']['outlier_threshold']
            )
            
            # Create time features
            data = self.preprocessor.create_time_features(data)
            
            # Calculate volatility (target variable)
            data['volatility'] = self.preprocessor.calculate_volatility(data)
            
            # Save preprocessed data
            self.preprocessor.save_preprocessed_data(data, 'preprocessed_data.csv')
            
            # Get preprocessing summary
            summary = self.preprocessor.get_preprocessing_summary(data)
            print("\n📊 Preprocessing Summary:")
            for key, value in summary.items():
                print(f"  {key}: {value}")
            
            print("✅ Data preprocessing completed successfully!")
            return data
            
        except Exception as e:
            print(f"❌ Error in data preprocessing: {e}")
            return None
    
    def step3_feature_engineering(self, data=None):
        """Step 3: Feature engineering"""
        print("=" * 60)
        print("STEP 3: FEATURE ENGINEERING")
        print("=" * 60)
        
        try:
            # Load data if not provided
            if data is None:
                data = pd.read_csv('data/preprocessed_data.csv')
                data['date'] = pd.to_datetime(data['date'])
            
            # Engineer all features
            engineered_data = self.feature_engineer.engineer_all_features(data)
            
            # Save engineered data
            engineered_data.to_csv('data/engineered_data.csv', index=False)
            
            # Get feature summary
            feature_summary = self.feature_engineer.get_feature_summary()
            print("\n🔧 Feature Engineering Summary:")
            for category, features in feature_summary.items():
                print(f"  {category}: {len(features)} features")
            
            print("✅ Feature engineering completed successfully!")
            return engineered_data
            
        except Exception as e:
            print(f"❌ Error in feature engineering: {e}")
            return None
    
    def step4_model_training(self, data=None):
        """Step 4: Model training"""
        print("=" * 60)
        print("STEP 4: MODEL TRAINING")
        print("=" * 60)
        
        try:
            # Load data if not provided
            if data is None:
                data = pd.read_csv('data/engineered_data.csv')
            
            # Prepare features and target
            feature_columns = [col for col in data.columns 
                             if col not in ['date', 'symbol', 'volatility']]
            
            X = data[feature_columns].values
            y = data['volatility'].values
            
            # Remove NaN values
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
            X = X[mask]
            y = y[mask]
            
            print(f"📊 Training data shape: X={X.shape}, y={y.shape}")
            
            # Train all models
            models = self.model_trainer.train_all_models(
                X, y, 
                include_lstm=self.config['model_training']['include_lstm']
            )
            
            # Get model summary
            summary = self.model_trainer.get_model_summary()
            print("\n🏆 Model Performance Summary:")
            print(summary)
            
            # Save models
            self.model_trainer.save_models('models/')
            
            print("✅ Model training completed successfully!")
            return models, X, y
            
        except Exception as e:
            print(f"❌ Error in model training: {e}")
            return None, None, None
    
    def step5_model_evaluation(self, models, X, y):
        """Step 5: Model evaluation"""
        print("=" * 60)
        print("STEP 5: MODEL EVALUATION")
        print("=" * 60)
        
        try:
            # Split data for evaluation
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=self.config['model_training']['test_size'],
                random_state=self.config['model_training']['random_state']
            )
            
            # Evaluate all models
            evaluation_summary = self.evaluator.evaluate_all_models(models, X_test, y_test)
            
            print("\n📈 Evaluation Summary:")
            print(evaluation_summary)
            
            # Generate evaluation report
            if self.config['evaluation']['save_reports']:
                report = self.evaluator.generate_evaluation_report('reports/')
            
            # Create interactive comparison
            if self.config['evaluation']['save_plots']:
                self.evaluator.create_interactive_comparison('reports/')
            
            print("✅ Model evaluation completed successfully!")
            return evaluation_summary
            
        except Exception as e:
            print(f"❌ Error in model evaluation: {e}")
            return None
    
    def step6_deployment_preparation(self):
        """Step 6: Prepare for deployment"""
        print("=" * 60)
        print("STEP 6: DEPLOYMENT PREPARATION")
        print("=" * 60)
        
        try:
            # Create deployment scripts
            self.create_deployment_scripts()
            
            # Create documentation
            self.create_documentation()
            
            print("✅ Deployment preparation completed successfully!")
            
        except Exception as e:
            print(f"❌ Error in deployment preparation: {e}")
    
    def create_deployment_scripts(self):
        """Create deployment scripts"""
        # Create run_streamlit.py
        streamlit_script = '''"""
Streamlit Deployment Script
Run this script to launch the Streamlit web application
"""

import subprocess
import sys
import os

def run_streamlit():
    """Run the Streamlit application"""
    try:
        # Change to the src/deployment directory
        os.chdir('src/deployment')
        
        # Run streamlit app
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'streamlit_app.py',
            '--server.port', '8501',
            '--server.address', 'localhost'
        ])
    except Exception as e:
        print(f"Error running Streamlit: {e}")

if __name__ == "__main__":
    run_streamlit()
'''
        
        with open('run_streamlit.py', 'w') as f:
            f.write(streamlit_script)
        
        # Create run_pipeline.py
        pipeline_script = '''"""
Pipeline Runner Script
Run this script to execute the complete pipeline
"""

from main_pipeline import CryptoVolatilityPipeline

def main():
    """Run the complete pipeline"""
    # Initialize pipeline
    pipeline = CryptoVolatilityPipeline()
    
    # Run all steps
    print("🚀 Starting Cryptocurrency Volatility Prediction Pipeline")
    
    # Step 1: Generate data
    data = pipeline.step1_generate_data()
    
    # Step 2: Preprocess data
    preprocessed_data = pipeline.step2_preprocess_data(data)
    
    # Step 3: Feature engineering
    engineered_data = pipeline.step3_feature_engineering(preprocessed_data)
    
    # Step 4: Model training
    models, X, y = pipeline.step4_model_training(engineered_data)
    
    # Step 5: Model evaluation
    evaluation = pipeline.step5_model_evaluation(models, X, y)
    
    # Step 6: Deployment preparation
    pipeline.step6_deployment_preparation()
    
    print("🎉 Pipeline completed successfully!")
    print("📊 Check the 'reports/' directory for evaluation results")
    print("🌐 Run 'python run_streamlit.py' to launch the web application")

if __name__ == "__main__":
    main()
'''
        
        with open('run_pipeline.py', 'w') as f:
            f.write(pipeline_script)
    
    def create_documentation(self):
        """Create project documentation"""
        # Create HLD document
        hld_content = '''# High-Level Design (HLD) Document

## Cryptocurrency Volatility Prediction System

### 1. System Overview
The Cryptocurrency Volatility Prediction system is a machine learning-based application that forecasts cryptocurrency volatility using historical market data and technical indicators.

### 2. Architecture Components

#### 2.1 Data Layer
- **Data Generation**: Synthetic cryptocurrency data generation
- **Data Storage**: CSV files for raw and processed data
- **Data Preprocessing**: Cleaning, normalization, and feature creation

#### 2.2 Processing Layer
- **Feature Engineering**: Technical indicators and volatility features
- **Model Training**: Multiple ML algorithms (Random Forest, XGBoost, LSTM, etc.)
- **Model Evaluation**: Performance metrics and comparison

#### 2.3 Application Layer
- **Web Interface**: Streamlit application for user interaction
- **API**: RESTful API for programmatic access
- **Visualization**: Interactive charts and reports

### 3. Technology Stack
- **Python**: Core programming language
- **Pandas/NumPy**: Data manipulation
- **Scikit-learn**: Traditional ML models
- **TensorFlow/Keras**: Deep learning (LSTM)
- **Streamlit**: Web interface
- **Plotly**: Interactive visualizations

### 4. Data Flow
1. Data Generation → Raw Data Storage
2. Preprocessing → Clean Data
3. Feature Engineering → Enhanced Features
4. Model Training → Trained Models
5. Evaluation → Performance Reports
6. Deployment → Web Application

### 5. Key Features
- Multi-model approach for robust predictions
- Comprehensive feature engineering (100+ features)
- Real-time predictions via web interface
- Detailed performance analysis and visualization
'''
        
        with open('docs/HLD.md', 'w') as f:
            f.write(hld_content)
        
        # Create LLD document
        lld_content = '''# Low-Level Design (LLD) Document

## Cryptocurrency Volatility Prediction System

### 1. Module Design

#### 1.1 Data Processing Module
```python
class CryptoDataPreprocessor:
    - load_data(): Load CSV data
    - handle_missing_values(): Impute missing data
    - remove_outliers(): Remove statistical outliers
    - normalize_features(): Scale numerical features
    - calculate_volatility(): Compute target variable
```

#### 1.2 Feature Engineering Module
```python
class CryptoFeatureEngineer:
    - create_price_features(): OHLC-based features
    - create_volume_features(): Volume analysis
    - create_technical_indicators(): TA-Lib indicators
    - create_volatility_features(): Volatility measures
    - create_liquidity_features(): Liquidity ratios
```

#### 1.3 Model Training Module
```python
class CryptoModelTrainer:
    - train_random_forest(): Random Forest model
    - train_xgboost(): XGBoost model
    - train_lstm(): LSTM neural network
    - train_linear_models(): Linear regression variants
    - evaluate_models(): Performance assessment
```

#### 1.4 Evaluation Module
```python
class CryptoModelEvaluator:
    - calculate_metrics(): RMSE, MAE, R²
    - plot_predictions(): Visualization
    - generate_report(): Performance report
    - compare_models(): Model comparison
```

### 2. Data Structures

#### 2.1 Input Data Format
```python
{
    'date': datetime,
    'symbol': str,
    'open': float,
    'high': float,
    'low': float,
    'close': float,
    'volume': float,
    'market_cap': float
}
```

#### 2.2 Feature Matrix
```python
X = np.array([feature1, feature2, ..., featureN])
y = np.array([volatility_values])
```

### 3. Algorithm Details

#### 3.1 Volatility Calculation
```python
# Rolling volatility (30-day window)
volatility = returns.rolling(window=30).std() * sqrt(252)
```

#### 3.2 Feature Engineering
- Price ratios and momentum indicators
- Technical indicators (RSI, MACD, Bollinger Bands)
- Volatility measures (Parkinson, Garman-Klass)
- Liquidity ratios (Amihud illiquidity)

#### 3.3 Model Training
- Train/Test split: 80/20
- Cross-validation for hyperparameter tuning
- Early stopping for LSTM models
- Model persistence using joblib/pickle

### 4. Configuration Management
```python
config = {
    'data': {'start_date': '2020-01-01', 'num_cryptos': 50},
    'preprocessing': {'scaler_type': 'standard'},
    'model_training': {'test_size': 0.2, 'random_state': 42},
    'evaluation': {'save_plots': True, 'save_reports': True}
}
```

### 5. Error Handling
- Data validation and integrity checks
- Exception handling for model training
- Graceful degradation for missing data
- Logging for debugging and monitoring
'''
        
        with open('docs/LLD.md', 'w') as f:
            f.write(lld_content)
    
    def run_complete_pipeline(self):
        """Run the complete pipeline"""
        print("🚀 Starting Cryptocurrency Volatility Prediction Pipeline")
        print("=" * 80)
        
        # Step 1: Generate data
        data = self.step1_generate_data()
        if data is None:
            print("❌ Pipeline failed at data generation step")
            return False
        
        # Step 2: Preprocess data
        preprocessed_data = self.step2_preprocess_data(data)
        if preprocessed_data is None:
            print("❌ Pipeline failed at preprocessing step")
            return False
        
        # Step 3: Feature engineering
        engineered_data = self.step3_feature_engineering(preprocessed_data)
        if engineered_data is None:
            print("❌ Pipeline failed at feature engineering step")
            return False
        
        # Step 4: Model training
        models, X, y = self.step4_model_training(engineered_data)
        if models is None:
            print("❌ Pipeline failed at model training step")
            return False
        
        # Step 5: Model evaluation
        evaluation = self.step5_model_evaluation(models, X, y)
        if evaluation is None:
            print("❌ Pipeline failed at evaluation step")
            return False
        
        # Step 6: Deployment preparation
        self.step6_deployment_preparation()
        
        print("=" * 80)
        print("🎉 Pipeline completed successfully!")
        print("📊 Check the 'reports/' directory for evaluation results")
        print("🌐 Run 'python run_streamlit.py' to launch the web application")
        
        return True

def main():
    """Main function to run the pipeline"""
    # Initialize pipeline
    pipeline = CryptoVolatilityPipeline()
    
    # Run complete pipeline
    success = pipeline.run_complete_pipeline()
    
    if success:
        print("\n✅ All steps completed successfully!")
    else:
        print("\n❌ Pipeline failed. Check the error messages above.")

if __name__ == "__main__":
    main()
