"""
Data Preprocessing Module for Cryptocurrency Volatility Prediction
Handles missing values, normalization, and data consistency
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class CryptoDataPreprocessor:
    """Data preprocessing class for cryptocurrency data"""
    
    def __init__(self, scaler_type='standard'):
        """
        Initialize preprocessor
        
        Args:
            scaler_type (str): Type of scaler ('standard' or 'minmax')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        self.imputer = None
        self.feature_columns = None
        
    def load_data(self, file_path):
        """
        Load data from CSV file
        
        Args:
            file_path (str): Path to CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            print(f"Data loaded successfully: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def handle_missing_values(self, df, strategy='mean'):
        """
        Handle missing values in the dataset
        
        Args:
            df (pd.DataFrame): Input dataframe
            strategy (str): Imputation strategy ('mean', 'median', 'forward', 'backward')
            
        Returns:
            pd.DataFrame: Dataframe with missing values handled
        """
        print("Handling missing values...")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
        else:
            print("No missing values found.")
            return df
        
        # Handle missing values based on strategy
        if strategy in ['mean', 'median']:
            self.imputer = SimpleImputer(strategy=strategy)
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            df[numeric_columns] = self.imputer.fit_transform(df[numeric_columns])
        elif strategy == 'forward':
            df = df.fillna(method='ffill')
        elif strategy == 'backward':
            df = df.fillna(method='bfill')
        
        print("Missing values handled successfully.")
        return df
    
    def remove_outliers(self, df, columns=None, method='iqr', threshold=1.5):
        """
        Remove outliers from numerical columns
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to process (None for all numeric)
            method (str): Outlier detection method ('iqr' or 'zscore')
            threshold (float): Threshold for outlier detection
            
        Returns:
            pd.DataFrame: Dataframe with outliers removed
        """
        print("Removing outliers...")
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        original_shape = df.shape
        
        for column in columns:
            if column in df.columns:
                if method == 'iqr':
                    Q1 = df[column].quantile(0.25)
                    Q3 = df[column].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
                elif method == 'zscore':
                    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
                    df = df[z_scores < threshold]
        
        print(f"Outliers removed: {original_shape[0] - df.shape[0]} rows")
        return df
    
    def normalize_features(self, df, columns=None, fit=True):
        """
        Normalize numerical features
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to normalize (None for all numeric)
            fit (bool): Whether to fit the scaler or use existing one
            
        Returns:
            pd.DataFrame: Dataframe with normalized features
        """
        print("Normalizing features...")
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove date and symbol columns if present
        columns = [col for col in columns if col not in ['date', 'symbol']]
        
        if fit:
            if self.scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
            
            self.scaler.fit(df[columns])
            self.feature_columns = columns
        
        if self.scaler is not None:
            df[columns] = self.scaler.transform(df[columns])
        
        print("Features normalized successfully.")
        return df
    
    def create_time_features(self, df):
        """
        Create time-based features from date column
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with time features
        """
        print("Creating time features...")
        
        if 'date' in df.columns:
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['day_of_week'] = df['date'].dt.dayofweek
            df['quarter'] = df['date'].dt.quarter
            df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
            df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        
        print("Time features created successfully.")
        return df
    
    def prepare_data(self, df, target_column='volatility', sequence_length=30):
        """
        Prepare data for model training
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_column (str): Target variable column
            sequence_length (int): Length of sequence for time series models
            
        Returns:
            tuple: (X, y) prepared for model training
        """
        print("Preparing data for model training...")
        
        # Sort by date and symbol
        df = df.sort_values(['symbol', 'date'])
        
        # Create target variable (volatility) if not exists
        if target_column not in df.columns:
            df[target_column] = self.calculate_volatility(df)
        
        # Remove rows with NaN target values
        df = df.dropna(subset=[target_column])
        
        # Prepare features and target
        feature_columns = [col for col in df.columns 
                         if col not in ['date', 'symbol', target_column]]
        
        X = df[feature_columns].values
        y = df[target_column].values
        
        print(f"Data prepared: X shape {X.shape}, y shape {y.shape}")
        return X, y
    
    def calculate_volatility(self, df, window=30):
        """
        Calculate volatility as target variable
        
        Args:
            df (pd.DataFrame): Input dataframe
            window (int): Rolling window for volatility calculation
            
        Returns:
            pd.Series: Volatility values
        """
        print("Calculating volatility...")
        
        # Calculate daily returns
        df['returns'] = df.groupby('symbol')['close'].pct_change()
        
        # Calculate rolling volatility
        volatility = df.groupby('symbol')['returns'].rolling(
            window=window, min_periods=1
        ).std().reset_index(0, drop=True)
        
        # Annualize volatility (assuming daily data)
        volatility = volatility * np.sqrt(252)
        
        print("Volatility calculated successfully.")
        return volatility
    
    def save_preprocessed_data(self, df, filename='preprocessed_data.csv'):
        """Save preprocessed data to CSV"""
        df.to_csv(f'data/{filename}', index=False)
        print(f"Preprocessed data saved to data/{filename}")
    
    def get_preprocessing_summary(self, df):
        """Get summary of preprocessing steps"""
        summary = {
            'original_shape': df.shape,
            'missing_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df.select_dtypes(include=['object']).columns),
            'date_range': f"{df['date'].min()} to {df['date'].max()}",
            'unique_symbols': df['symbol'].nunique()
        }
        return summary

if __name__ == "__main__":
    # Example usage
    preprocessor = CryptoDataPreprocessor()
    
    # Load and preprocess data
    df = preprocessor.load_data('data/crypto_data.csv')
    if df is not None:
        df = preprocessor.handle_missing_values(df)
        df = preprocessor.remove_outliers(df)
        df = preprocessor.create_time_features(df)
        df = preprocessor.normalize_features(df)
        
        # Save preprocessed data
        preprocessor.save_preprocessed_data(df)
        
        # Get summary
        summary = preprocessor.get_preprocessing_summary(df)
        print("\nPreprocessing Summary:")
        for key, value in summary.items():
            print(f"{key}: {value}")
