"""
Feature Engineering Module for Cryptocurrency Volatility Prediction
Creates technical indicators, volatility features, and liquidity ratios
"""

import pandas as pd
import numpy as np
import ta
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice, OnBalanceVolumeIndicator

class CryptoFeatureEngineer:
    """Feature engineering class for cryptocurrency data"""
    
    def __init__(self):
        """Initialize feature engineer"""
        self.feature_columns = []
        
    def create_price_features(self, df):
        """
        Create price-based features
        
        Args:
            df (pd.DataFrame): Input dataframe with OHLC data
            
        Returns:
            pd.DataFrame: Dataframe with price features
        """
        print("Creating price-based features...")
        
        # Price ratios
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        df['high_close_ratio'] = df['high'] / df['close']
        df['low_close_ratio'] = df['low'] / df['close']
        
        # Price ranges
        df['daily_range'] = df['high'] - df['low']
        df['daily_range_pct'] = (df['high'] - df['low']) / df['open'] * 100
        
        # Price momentum
        df['price_momentum'] = df.groupby('symbol')['close'].pct_change()
        df['price_momentum_5d'] = df.groupby('symbol')['close'].pct_change(5)
        df['price_momentum_10d'] = df.groupby('symbol')['close'].pct_change(10)
        
        # Price volatility
        df['price_volatility_5d'] = df.groupby('symbol')['close'].rolling(5).std().reset_index(0, drop=True)
        df['price_volatility_10d'] = df.groupby('symbol')['close'].rolling(10).std().reset_index(0, drop=True)
        df['price_volatility_20d'] = df.groupby('symbol')['close'].rolling(20).std().reset_index(0, drop=True)
        
        self.feature_columns.extend([
            'high_low_ratio', 'close_open_ratio', 'high_close_ratio', 'low_close_ratio',
            'daily_range', 'daily_range_pct', 'price_momentum', 'price_momentum_5d',
            'price_momentum_10d', 'price_volatility_5d', 'price_volatility_10d', 'price_volatility_20d'
        ])
        
        print("Price-based features created successfully.")
        return df
    
    def create_volume_features(self, df):
        """
        Create volume-based features
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with volume features
        """
        print("Creating volume-based features...")
        
        # Volume ratios
        df['volume_price_ratio'] = df['volume'] / df['close']
        df['volume_market_cap_ratio'] = df['volume'] / df['market_cap']
        
        # Volume momentum
        df['volume_momentum'] = df.groupby('symbol')['volume'].pct_change()
        df['volume_momentum_5d'] = df.groupby('symbol')['volume'].pct_change(5)
        df['volume_momentum_10d'] = df.groupby('symbol')['volume'].pct_change(10)
        
        # Volume moving averages
        df['volume_sma_5d'] = df.groupby('symbol')['volume'].rolling(5).mean().reset_index(0, drop=True)
        df['volume_sma_10d'] = df.groupby('symbol')['volume'].rolling(10).mean().reset_index(0, drop=True)
        df['volume_sma_20d'] = df.groupby('symbol')['volume'].rolling(20).mean().reset_index(0, drop=True)
        
        # Volume volatility
        df['volume_volatility_5d'] = df.groupby('symbol')['volume'].rolling(5).std().reset_index(0, drop=True)
        df['volume_volatility_10d'] = df.groupby('symbol')['volume'].rolling(10).std().reset_index(0, drop=True)
        
        # Relative volume
        df['relative_volume'] = df['volume'] / df['volume_sma_20d']
        
        self.feature_columns.extend([
            'volume_price_ratio', 'volume_market_cap_ratio', 'volume_momentum',
            'volume_momentum_5d', 'volume_momentum_10d', 'volume_sma_5d', 'volume_sma_10d',
            'volume_sma_20d', 'volume_volatility_5d', 'volume_volatility_10d', 'relative_volume'
        ])
        
        print("Volume-based features created successfully.")
        return df
    
    def create_technical_indicators(self, df):
        """
        Create technical indicators using TA library
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with technical indicators
        """
        print("Creating technical indicators...")
        
        # Group by symbol to calculate indicators for each cryptocurrency
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            
            # Moving averages
            sma_5 = SMAIndicator(close=symbol_data['close'], window=5)
            sma_10 = SMAIndicator(close=symbol_data['close'], window=10)
            sma_20 = SMAIndicator(close=symbol_data['close'], window=20)
            sma_50 = SMAIndicator(close=symbol_data['close'], window=50)
            
            ema_12 = EMAIndicator(close=symbol_data['close'], window=12)
            ema_26 = EMAIndicator(close=symbol_data['close'], window=26)
            
            symbol_data['sma_5'] = sma_5.sma_indicator()
            symbol_data['sma_10'] = sma_10.sma_indicator()
            symbol_data['sma_20'] = sma_20.sma_indicator()
            symbol_data['sma_50'] = sma_50.sma_indicator()
            symbol_data['ema_12'] = ema_12.ema_indicator()
            symbol_data['ema_26'] = ema_26.ema_indicator()
            
            # MACD
            macd = MACD(close=symbol_data['close'])
            symbol_data['macd'] = macd.macd()
            symbol_data['macd_signal'] = macd.macd_signal()
            symbol_data['macd_diff'] = macd.macd_diff()
            
            # RSI
            rsi = RSIIndicator(close=symbol_data['close'])
            symbol_data['rsi'] = rsi.rsi()
            
            # Bollinger Bands
            bb = BollingerBands(close=symbol_data['close'])
            symbol_data['bb_upper'] = bb.bollinger_hband()
            symbol_data['bb_middle'] = bb.bollinger_mavg()
            symbol_data['bb_lower'] = bb.bollinger_lband()
            symbol_data['bb_width'] = bb.bollinger_wband()
            symbol_data['bb_percent'] = bb.bollinger_pband()
            
            # Stochastic Oscillator
            stoch = StochasticOscillator(high=symbol_data['high'], low=symbol_data['low'], close=symbol_data['close'])
            symbol_data['stoch_k'] = stoch.stoch()
            symbol_data['stoch_d'] = stoch.stoch_signal()
            
            # Average True Range
            atr = AverageTrueRange(high=symbol_data['high'], low=symbol_data['low'], close=symbol_data['close'])
            symbol_data['atr'] = atr.average_true_range()
            
            # On Balance Volume
            obv = OnBalanceVolumeIndicator(close=symbol_data['close'], volume=symbol_data['volume'])
            symbol_data['obv'] = obv.on_balance_volume()
            
            # Update the main dataframe
            df.loc[df['symbol'] == symbol, symbol_data.columns] = symbol_data
        
        # Create additional features from technical indicators
        df['price_vs_sma_20'] = (df['close'] - df['sma_20']) / df['sma_20']
        df['price_vs_sma_50'] = (df['close'] - df['sma_50']) / df['sma_50']
        df['sma_cross'] = (df['sma_5'] > df['sma_20']).astype(int)
        df['ema_cross'] = (df['ema_12'] > df['ema_26']).astype(int)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        self.feature_columns.extend([
            'sma_5', 'sma_10', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
            'macd', 'macd_signal', 'macd_diff', 'rsi', 'bb_upper', 'bb_middle',
            'bb_lower', 'bb_width', 'bb_percent', 'stoch_k', 'stoch_d', 'atr', 'obv',
            'price_vs_sma_20', 'price_vs_sma_50', 'sma_cross', 'ema_cross', 'bb_position'
        ])
        
        print("Technical indicators created successfully.")
        return df
    
    def create_volatility_features(self, df):
        """
        Create volatility-specific features
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with volatility features
        """
        print("Creating volatility features...")
        
        # Calculate returns
        df['returns'] = df.groupby('symbol')['close'].pct_change()
        
        # Rolling volatility measures
        for window in [5, 10, 20, 30]:
            df[f'volatility_{window}d'] = df.groupby('symbol')['returns'].rolling(
                window, min_periods=1
            ).std().reset_index(0, drop=True) * np.sqrt(252)
            
            df[f'volatility_high_{window}d'] = df.groupby('symbol')['high'].rolling(
                window, min_periods=1
            ).std().reset_index(0, drop=True) / df.groupby('symbol')['high'].rolling(
                window, min_periods=1
            ).mean().reset_index(0, drop=True)
        
        # Parkinson volatility (using high-low range)
        df['parkinson_volatility'] = np.sqrt(
            (1 / (4 * np.log(2))) * 
            ((np.log(df['high'] / df['low']) ** 2).rolling(20).mean())
        ) * np.sqrt(252)
        
        # Garman-Klass volatility
        df['garman_klass_volatility'] = np.sqrt(
            (0.5 * (np.log(df['high'] / df['low']) ** 2) - 
             (2 * np.log(2) - 1) * (np.log(df['close'] / df['open']) ** 2)).rolling(20).mean()
        ) * np.sqrt(252)
        
        # Volatility ratios
        df['volatility_ratio_5_20'] = df['volatility_5d'] / df['volatility_20d']
        df['volatility_ratio_10_30'] = df['volatility_10d'] / df['volatility_30d']
        
        # Volatility momentum
        df['volatility_momentum'] = df.groupby('symbol')['volatility_20d'].pct_change()
        df['volatility_momentum_5d'] = df.groupby('symbol')['volatility_20d'].pct_change(5)
        
        self.feature_columns.extend([
            'volatility_5d', 'volatility_10d', 'volatility_20d', 'volatility_30d',
            'volatility_high_5d', 'volatility_high_10d', 'volatility_high_20d', 'volatility_high_30d',
            'parkinson_volatility', 'garman_klass_volatility', 'volatility_ratio_5_20',
            'volatility_ratio_10_30', 'volatility_momentum', 'volatility_momentum_5d'
        ])
        
        print("Volatility features created successfully.")
        return df
    
    def create_liquidity_features(self, df):
        """
        Create liquidity-related features
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with liquidity features
        """
        print("Creating liquidity features...")
        
        # Liquidity ratios
        df['amihud_illiquidity'] = abs(df['returns']) / df['volume']
        df['turnover_ratio'] = df['volume'] / df['market_cap']
        df['volume_market_cap_ratio'] = df['volume'] / df['market_cap']
        
        # Bid-ask spread proxy (using high-low spread)
        df['spread_proxy'] = (df['high'] - df['low']) / df['close']
        
        # Liquidity moving averages
        df['liquidity_sma_5d'] = df.groupby('symbol')['volume_market_cap_ratio'].rolling(5).mean().reset_index(0, drop=True)
        df['liquidity_sma_10d'] = df.groupby('symbol')['volume_market_cap_ratio'].rolling(10).mean().reset_index(0, drop=True)
        df['liquidity_sma_20d'] = df.groupby('symbol')['volume_market_cap_ratio'].rolling(20).mean().reset_index(0, drop=True)
        
        # Liquidity momentum
        df['liquidity_momentum'] = df.groupby('symbol')['volume_market_cap_ratio'].pct_change()
        df['liquidity_momentum_5d'] = df.groupby('symbol')['volume_market_cap_ratio'].pct_change(5)
        
        # Market efficiency ratio
        df['market_efficiency_ratio'] = abs(df['returns']) / df['spread_proxy']
        
        self.feature_columns.extend([
            'amihud_illiquidity', 'turnover_ratio', 'volume_market_cap_ratio', 'spread_proxy',
            'liquidity_sma_5d', 'liquidity_sma_10d', 'liquidity_sma_20d', 'liquidity_momentum',
            'liquidity_momentum_5d', 'market_efficiency_ratio'
        ])
        
        print("Liquidity features created successfully.")
        return df
    
    def create_lag_features(self, df, lags=[1, 2, 3, 5, 10]):
        """
        Create lagged features
        
        Args:
            df (pd.DataFrame): Input dataframe
            lags (list): List of lag periods
            
        Returns:
            pd.DataFrame: Dataframe with lag features
        """
        print("Creating lag features...")
        
        # Features to lag
        lag_features = ['close', 'volume', 'returns', 'volatility_20d', 'rsi', 'macd']
        
        for feature in lag_features:
            if feature in df.columns:
                for lag in lags:
                    df[f'{feature}_lag_{lag}'] = df.groupby('symbol')[feature].shift(lag)
                    self.feature_columns.append(f'{feature}_lag_{lag}')
        
        print("Lag features created successfully.")
        return df
    
    def engineer_all_features(self, df):
        """
        Create all features for the dataset
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with all engineered features
        """
        print("Starting comprehensive feature engineering...")
        
        # Create all feature types
        df = self.create_price_features(df)
        df = self.create_volume_features(df)
        df = self.create_technical_indicators(df)
        df = self.create_volatility_features(df)
        df = self.create_liquidity_features(df)
        df = self.create_lag_features(df)
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Fill remaining NaN values with forward fill then backward fill
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        print(f"Feature engineering completed. Total features: {len(self.feature_columns)}")
        return df
    
    def get_feature_summary(self):
        """Get summary of created features"""
        feature_categories = {
            'Price Features': [f for f in self.feature_columns if any(x in f for x in ['ratio', 'momentum', 'range'])],
            'Volume Features': [f for f in self.feature_columns if 'volume' in f],
            'Technical Indicators': [f for f in self.feature_columns if any(x in f for x in ['sma', 'ema', 'macd', 'rsi', 'bb', 'stoch', 'atr', 'obv'])],
            'Volatility Features': [f for f in self.feature_columns if 'volatility' in f],
            'Liquidity Features': [f for f in self.feature_columns if any(x in f for x in ['liquidity', 'amihud', 'turnover', 'spread'])],
            'Lag Features': [f for f in self.feature_columns if 'lag' in f]
        }
        
        return feature_categories

if __name__ == "__main__":
    # Example usage
    feature_engineer = CryptoFeatureEngineer()
    
    # Load data
    df = pd.read_csv('data/crypto_data.csv')
    df['date'] = pd.to_datetime(df['date'])
    
    # Engineer features
    df = feature_engineer.engineer_all_features(df)
    
    # Save engineered data
    df.to_csv('data/engineered_data.csv', index=False)
    
    # Get feature summary
    feature_summary = feature_engineer.get_feature_summary()
    print("\nFeature Engineering Summary:")
    for category, features in feature_summary.items():
        print(f"{category}: {len(features)} features")
        if len(features) <= 5:
            print(f"  {features}")
        else:
            print(f"  {features[:5]} ... and {len(features)-5} more")
