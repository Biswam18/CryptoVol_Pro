"""
Beautiful Cryptocurrency Volatility Prediction App
Modern, professional UI with interactive features
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import sys
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.preprocessor import CryptoDataPreprocessor
from feature_engineering.feature_engineer import CryptoFeatureEngineer
from models.model_trainer import CryptoModelTrainer
from evaluation.model_evaluator import CryptoModelEvaluator

# Page configuration
st.set_page_config(
    page_title="Crypto Volatility Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    /* Main styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0;
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .header-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .header-subtitle {
        color: #e0e6ed;
        font-size: 1.2rem;
        text-align: center;
        opacity: 0.9;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #667eea;
        margin-bottom: 1rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1e3c72;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        color: #6c757d;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Chart containers */
    .chart-container {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
    }
    
    /* Success/Error messages */
    .success-box {
        background: linear-gradient(90deg, #28a745 0%, #20c997 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 600;
    }
    
    .error-box {
        background: linear-gradient(90deg, #dc3545 0%, #fd7e14 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 600;
    }
    
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

class BeautifulCryptoVolatilityApp:
    """Beautiful Cryptocurrency Volatility Prediction App"""
    
    def __init__(self):
        """Initialize the beautiful app"""
        self.preprocessor = CryptoDataPreprocessor()
        self.feature_engineer = CryptoFeatureEngineer()
        self.model_trainer = CryptoModelTrainer()
        self.evaluator = CryptoModelEvaluator()
        
        # Load models and data
        self.load_models()
        self.load_data()
        
        # Initialize session state
        if 'current_page' not in st.session_state:
            st.session_state.current_page = 'Home'
    
    def load_models(self):
        """Load trained models"""
        try:
            self.models = {}
            model_path = '../../models/'
            
            if os.path.exists(model_path):
                # Load traditional ML models
                for model_name in ['RandomForest', 'XGBoost', 'GradientBoosting', 
                                  'LinearRegression', 'Ridge', 'Lasso', 'SVR']:
                    model_file = f'{model_path}{model_name}_model.pkl'
                    if os.path.exists(model_file):
                        self.models[model_name] = joblib.load(model_file)
                
                # Load model scores
                scores_file = f'{model_path}model_scores.pkl'
                if os.path.exists(scores_file):
                    self.model_scores = joblib.load(scores_file)
                else:
                    self.model_scores = {}
                
                st.session_state.models_loaded = len(self.models)
            else:
                st.session_state.models_loaded = 0
                
        except Exception as e:
            st.error(f"Error loading models: {e}")
            st.session_state.models_loaded = 0
    
    def load_data(self):
        """Load engineered data"""
        try:
            data_path = '../../data/engineered_data.csv'
            if os.path.exists(data_path):
                self.data = pd.read_csv(data_path)
                self.data['date'] = pd.to_datetime(self.data['date'])
                st.session_state.data_loaded = True
            else:
                st.session_state.data_loaded = False
        except Exception as e:
            st.error(f"Error loading data: {e}")
            st.session_state.data_loaded = False
    
    def beautiful_header(self):
        """Create beautiful header"""
        st.markdown("""
        <div class="header-container">
            <div class="header-title">🚀 Crypto Volatility Predictor</div>
            <div class="header-subtitle">
                Advanced Machine Learning for Cryptocurrency Volatility Forecasting
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def create_metric_card(self, title, value, subtitle="", icon="📊"):
        """Create beautiful metric card"""
        st.markdown(f"""
        <div class="metric-card">
            <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                <span style="font-size: 2rem; margin-right: 1rem;">{icon}</span>
                <div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-label">{title}</div>
                    {f'<div style="color: #6c757d; font-size: 0.8rem; margin-top: 0.5rem;">{subtitle}</div>' if subtitle else ''}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def sidebar_navigation(self):
        """Beautiful sidebar navigation"""
        st.sidebar.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <h2 style="color: #1e3c72; margin-bottom: 2rem;">🎯 Navigation</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Navigation buttons
        if st.sidebar.button("🏠 Home", use_container_width=True):
            st.session_state.current_page = 'Home'
        
        if st.sidebar.button("📊 Data Analysis", use_container_width=True):
            st.session_state.current_page = 'Data Analysis'
        
        if st.sidebar.button("🎯 Model Predictions", use_container_width=True):
            st.session_state.current_page = 'Model Predictions'
        
        if st.sidebar.button("📈 Model Performance", use_container_width=True):
            st.session_state.current_page = 'Model Performance'
        
        if st.sidebar.button("⚙️ Settings", use_container_width=True):
            st.session_state.current_page = 'Settings'
        
        # System status
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🔧 System Status")
        
        if st.session_state.get('models_loaded', 0) > 0:
            st.sidebar.success(f"✅ {st.session_state.models_loaded} Models Loaded")
        else:
            st.sidebar.error("❌ No Models Available")
        
        if st.session_state.get('data_loaded', False):
            st.sidebar.success("✅ Data Loaded")
        else:
            st.sidebar.error("❌ Data Not Available")
    
    def home_page(self):
        """Beautiful home page"""
        self.beautiful_header()
        
        # Welcome message
        st.markdown("""
        <div style="text-align: center; margin: 2rem 0;">
            <h2 style="color: #1e3c72; margin-bottom: 1rem;">Welcome to the Future of Crypto Volatility Prediction</h2>
            <p style="color: #6c757d; font-size: 1.1rem; line-height: 1.6;">
                Leverage the power of advanced machine learning algorithms to predict cryptocurrency volatility 
                with unprecedented accuracy. Our system combines cutting-edge AI with comprehensive market analysis 
                to provide you with actionable insights for better trading decisions.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Key metrics in beautiful cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if hasattr(self, 'data') and self.data is not None:
                self.create_metric_card(
                    "Total Records", 
                    f"{len(self.data):,}", 
                    "Historical data points",
                    "📈"
                )
        
        with col2:
            if hasattr(self, 'data') and self.data is not None:
                self.create_metric_card(
                    "Cryptocurrencies", 
                    f"{self.data['symbol'].nunique()}", 
                    "Different assets analyzed",
                    "🪙"
                )
        
        with col3:
            if hasattr(self, 'models_loaded', 0):
                self.create_metric_card(
                    "ML Models", 
                    f"{st.session_state.get('models_loaded', 0)}", 
                    "Trained and ready",
                    "🤖"
                )
        
        # Features showcase
        st.markdown("""
        <div class="chart-container">
            <h3 style="color: #1e3c72; margin-bottom: 1.5rem;">🚀 Key Features</h3>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div style="background: white; padding: 1.5rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
                <h4 style="color: #667eea; margin-bottom: 1rem;">🎯 Advanced Predictions</h4>
                <ul style="color: #6c757d; line-height: 1.8;">
                    <li>Real-time volatility forecasting</li>
                    <li>Multiple ML algorithm support</li>
                    <li>High-accuracy predictions</li>
                    <li>Risk assessment tools</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background: white; padding: 1.5rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
                <h4 style="color: #667eea; margin-bottom: 1rem;">📊 Comprehensive Analysis</h4>
                <ul style="color: #6c757d; line-height: 1.8;">
                    <li>101+ engineered features</li>
                    <li>Interactive visualizations</li>
                    <li>Technical indicators</li>
                    <li>Performance metrics</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    def predictions_page(self):
        """Beautiful predictions page"""
        self.beautiful_header()
        
        if not hasattr(self, 'models') or not self.models:
            st.error("❌ Models not available. Please ensure the model files are in the correct location.")
            return
        
        st.markdown("""
        <div style="text-align: center; margin: 2rem 0;">
            <h2 style="color: #1e3c72; margin-bottom: 1rem;">🎯 Volatility Predictions</h2>
            <p style="color: #6c757d; font-size: 1.1rem;">
                Get real-time volatility predictions using our trained machine learning models.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Prediction form
        st.markdown("""
        <div class="chart-container">
            <h3 style="color: #1e3c72; margin-bottom: 1.5rem;">📝 Input Parameters</h3>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            symbol = st.text_input("Cryptocurrency Symbol", "BTC", help="Enter the cryptocurrency symbol (e.g., BTC, ETH)")
            open_price = st.number_input("Open Price (USD)", min_value=0.01, value=45000.0, step=100.0)
            high_price = st.number_input("High Price (USD)", min_value=0.01, value=46000.0, step=100.0)
            low_price = st.number_input("Low Price (USD)", min_value=0.01, value=44000.0, step=100.0)
        
        with col2:
            close_price = st.number_input("Close Price (USD)", min_value=0.01, value=45500.0, step=100.0)
            volume = st.number_input("Volume (24h)", min_value=0.01, value=2500000000.0, step=100000000.0)
            market_cap = st.number_input("Market Cap (USD)", min_value=0.01, value=850000000000.0, step=1000000000.0)
            selected_model = st.selectbox("Select Model", list(self.models.keys()), help="Choose your preferred ML model")
        
        # Make prediction button
        if st.button("🚀 Predict Volatility", use_container_width=True):
            with st.spinner("Processing prediction..."):
                try:
                    # Prepare input data
                    input_data = {
                        'date': datetime.now().strftime('%Y-%m-%d'),
                        'symbol': symbol,
                        'open': open_price,
                        'high': high_price,
                        'low': low_price,
                        'close': close_price,
                        'volume': volume,
                        'market_cap': market_cap
                    }
                    
                    # Make prediction
                    prediction = self.make_prediction(input_data, selected_model)
                    
                    if prediction is not None:
                        # Display result
                        st.markdown("""
                        <div class="success-box">
                            <h3 style="margin: 0;">🎯 Prediction Complete!</h3>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            self.create_metric_card(
                                "Predicted Volatility",
                                f"{prediction:.4f}",
                                "Annualized volatility",
                                "📊"
                            )
                        
                        with col2:
                            volatility_level = self.classify_volatility(prediction)
                            level_color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
                            self.create_metric_card(
                                "Volatility Level",
                                f"{level_color[volatility_level]} {volatility_level}",
                                "Risk classification",
                                "⚠️"
                            )
                        
                        with col3:
                            self.create_metric_card(
                                "Model Used",
                                selected_model,
                                "Algorithm selected",
                                "🤖"
                            )
                        
                        # Volatility interpretation
                        st.markdown("""
                        <div class="chart-container">
                            <h4 style="color: #1e3c72; margin-bottom: 1rem;">📊 Volatility Interpretation</h4>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if volatility_level == "Low":
                            st.info("🟢 **Low Volatility**: Market is relatively stable. Consider conservative trading strategies.")
                        elif volatility_level == "Medium":
                            st.warning("🟡 **Medium Volatility**: Moderate market fluctuations. Balanced risk-reward approach recommended.")
                        else:
                            st.error("🔴 **High Volatility**: Significant market movements expected. High-risk, high-reward opportunities.")
                        
                except Exception as e:
                    st.error(f"❌ Error making prediction: {e}")
    
    def make_prediction(self, input_data, model_name):
        """Make volatility prediction"""
        try:
            # Convert to DataFrame
            df = pd.DataFrame([input_data])
            df['date'] = pd.to_datetime(df['date'])
            
            # Engineer features
            engineered_data = self.feature_engineer.engineer_all_features(df)
            
            # Get feature columns (exclude date, symbol, volatility)
            feature_columns = [col for col in engineered_data.columns 
                             if col not in ['date', 'symbol', 'volatility']]
            
            X = engineered_data[feature_columns].values
            
            # Make prediction
            model = self.models[model_name]
            prediction = model.predict(X)[0]
            
            return prediction
            
        except Exception as e:
            st.error(f"Error in prediction: {e}")
            return None
    
    def classify_volatility(self, volatility):
        """Classify volatility level"""
        if volatility < 0.2:
            return "Low"
        elif volatility < 0.5:
            return "Medium"
        else:
            return "High"
    
    def main_page(self):
        """Main page router"""
        # Sidebar navigation
        self.sidebar_navigation()
        
        # Page routing
        if st.session_state.current_page == 'Home':
            self.home_page()
        elif st.session_state.current_page == 'Model Predictions':
            self.predictions_page()
        else:
            self.home_page()

def main():
    """Main function"""
    try:
        # Initialize app
        app = BeautifulCryptoVolatilityApp()
        
        # Run main page
        app.main_page()
        
    except Exception as e:
        st.error(f"❌ Application Error: {e}")
        st.error("Please check the console for more details.")

if __name__ == "__main__":
    main()
