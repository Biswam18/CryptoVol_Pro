"""
Model Trainer for Cryptocurrency Volatility Prediction
Implements multiple machine learning models for volatility forecasting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import warnings
warnings.filterwarnings('ignore')

class CryptoModelTrainer:
    """Model trainer class for cryptocurrency volatility prediction"""
    
    def __init__(self):
        """Initialize model trainer"""
        self.models = {}
        self.model_scores = {}
        self.best_model = None
        self.best_score = float('-inf')
        
    def prepare_sequences(self, X, y, sequence_length=30):
        """
        Prepare sequences for LSTM model
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            sequence_length (int): Length of input sequences
            
        Returns:
            tuple: (X_sequences, y_sequences)
        """
        X_sequences, y_sequences = [], []
        
        for i in range(sequence_length, len(X)):
            X_sequences.append(X[i-sequence_length:i])
            y_sequences.append(y[i])
        
        return np.array(X_sequences), np.array(y_sequences)
    
    def build_lstm_model(self, input_shape, units=50, dropout=0.2):
        """
        Build LSTM model architecture
        
        Args:
            input_shape (tuple): Input shape for the model
            units (int): Number of LSTM units
            dropout (float): Dropout rate
            
        Returns:
            keras.Model: Compiled LSTM model
        """
        model = Sequential([
            LSTM(units=units, return_sequences=True, input_shape=input_shape),
            Dropout(dropout),
            LSTM(units=units, return_sequences=False),
            Dropout(dropout),
            Dense(units=25, activation='relu'),
            Dense(units=1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_lstm_model(self, X, y, sequence_length=30, epochs=100, batch_size=32):
        """
        Train LSTM model
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            sequence_length (int): Length of input sequences
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            
        Returns:
            keras.Model: Trained LSTM model
        """
        print("Training LSTM model...")
        
        # Prepare sequences
        X_sequences, y_sequences = self.prepare_sequences(X, y, sequence_length)
        
        # Split data
        split_idx = int(0.8 * len(X_sequences))
        X_train, X_test = X_sequences[:split_idx], X_sequences[split_idx:]
        y_train, y_test = y_sequences[:split_idx], y_sequences[split_idx:]
        
        # Build model
        model = self.build_lstm_model(
            input_shape=(X_sequences.shape[1], X_sequences.shape[2])
        )
        
        # Early stopping callback
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Evaluate model
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.model_scores['LSTM'] = {'mse': mse, 'mae': mae, 'r2': r2}
        
        print(f"LSTM Model - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return model
    
    def train_random_forest(self, X, y, n_estimators=100, max_depth=None):
        """
        Train Random Forest model
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            n_estimators (int): Number of trees
            max_depth (int): Maximum depth of trees
            
        Returns:
            RandomForestRegressor: Trained Random Forest model
        """
        print("Training Random Forest model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.model_scores['RandomForest'] = {'mse': mse, 'mae': mae, 'r2': r2}
        
        print(f"Random Forest - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return model
    
    def train_xgboost(self, X, y, n_estimators=100, max_depth=6):
        """
        Train XGBoost model
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            n_estimators (int): Number of boosting rounds
            max_depth (int): Maximum depth of trees
            
        Returns:
            xgb.XGBRegressor: Trained XGBoost model
        """
        print("Training XGBoost model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.model_scores['XGBoost'] = {'mse': mse, 'mae': mae, 'r2': r2}
        
        print(f"XGBoost - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return model
    
    def train_gradient_boosting(self, X, y, n_estimators=100, max_depth=6):
        """
        Train Gradient Boosting model
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            n_estimators (int): Number of boosting stages
            max_depth (int): Maximum depth of trees
            
        Returns:
            GradientBoostingRegressor: Trained Gradient Boosting model
        """
        print("Training Gradient Boosting model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.model_scores['GradientBoosting'] = {'mse': mse, 'mae': mae, 'r2': r2}
        
        print(f"Gradient Boosting - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return model
    
    def train_linear_models(self, X, y):
        """
        Train linear models (Linear Regression, Ridge, Lasso)
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            
        Returns:
            dict: Dictionary of trained linear models
        """
        print("Training linear models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        linear_models = {
            'LinearRegression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1)
        }
        
        trained_models = {}
        
        for name, model in linear_models.items():
            print(f"Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Evaluate model
            y_pred = model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            self.model_scores[name] = {'mse': mse, 'mae': mae, 'r2': r2}
            trained_models[name] = model
            
            print(f"{name} - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return trained_models
    
    def train_svr(self, X, y, kernel='rbf'):
        """
        Train Support Vector Regression model
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            kernel (str): Kernel type ('rbf', 'linear', 'poly')
            
        Returns:
            SVR: Trained SVR model
        """
        print("Training SVR model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = SVR(kernel=kernel, C=1.0, gamma='scale')
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.model_scores['SVR'] = {'mse': mse, 'mae': mae, 'r2': r2}
        
        print(f"SVR - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return model
    
    def train_all_models(self, X, y, include_lstm=True):
        """
        Train all models and select the best one
        
        Args:
            X (np.array): Feature array
            y (np.array): Target array
            include_lstm (bool): Whether to include LSTM model
            
        Returns:
            dict: Dictionary of all trained models
        """
        print("Training all models...")
        
        # Train traditional ML models
        self.models['RandomForest'] = self.train_random_forest(X, y)
        self.models['XGBoost'] = self.train_xgboost(X, y)
        self.models['GradientBoosting'] = self.train_gradient_boosting(X, y)
        
        # Train linear models
        linear_models = self.train_linear_models(X, y)
        self.models.update(linear_models)
        
        # Train SVR
        self.models['SVR'] = self.train_svr(X, y)
        
        # Train LSTM if requested
        if include_lstm:
            try:
                self.models['LSTM'] = self.train_lstm_model(X, y)
            except Exception as e:
                print(f"LSTM training failed: {e}")
        
        # Select best model based on R² score
        for model_name, scores in self.model_scores.items():
            if scores['r2'] > self.best_score:
                self.best_score = scores['r2']
                self.best_model = model_name
        
        print(f"\nBest model: {self.best_model} with R² score: {self.best_score:.4f}")
        
        return self.models
    
    def get_model_summary(self):
        """Get summary of all model performances"""
        summary_df = pd.DataFrame(self.model_scores).T
        summary_df = summary_df.sort_values('r2', ascending=False)
        return summary_df
    
    def save_models(self, filepath='models/'):
        """Save all trained models"""
        import os
        os.makedirs(filepath, exist_ok=True)
        
        for model_name, model in self.models.items():
            if model_name == 'LSTM':
                model.save(f'{filepath}{model_name}_model.h5')
            else:
                joblib.dump(model, f'{filepath}{model_name}_model.pkl')
        
        # Save model scores
        joblib.dump(self.model_scores, f'{filepath}model_scores.pkl')
        
        print(f"Models saved to {filepath}")
    
    def load_models(self, filepath='models/'):
        """Load saved models"""
        import os
        
        for model_name in ['RandomForest', 'XGBoost', 'GradientBoosting', 
                          'LinearRegression', 'Ridge', 'Lasso', 'SVR']:
            model_file = f'{filepath}{model_name}_model.pkl'
            if os.path.exists(model_file):
                self.models[model_name] = joblib.load(model_file)
        
        # Load LSTM model if exists
        lstm_file = f'{filepath}LSTM_model.h5'
        if os.path.exists(lstm_file):
            from tensorflow.keras.models import load_model
            self.models['LSTM'] = load_model(lstm_file)
        
        # Load model scores
        scores_file = f'{filepath}model_scores.pkl'
        if os.path.exists(scores_file):
            self.model_scores = joblib.load(scores_file)
        
        print("Models loaded successfully")

if __name__ == "__main__":
    # Example usage
    trainer = CryptoModelTrainer()
    
    # Load engineered data
    df = pd.read_csv('data/engineered_data.csv')
    
    # Prepare features and target
    feature_columns = [col for col in df.columns 
                      if col not in ['date', 'symbol', 'volatility']]
    
    X = df[feature_columns].values
    y = df['volatility'].values
    
    # Remove NaN values
    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X = X[mask]
    y = y[mask]
    
    # Train all models
    models = trainer.train_all_models(X, y, include_lstm=False)
    
    # Get model summary
    summary = trainer.get_model_summary()
    print("\nModel Performance Summary:")
    print(summary)
    
    # Save models
    trainer.save_models()
