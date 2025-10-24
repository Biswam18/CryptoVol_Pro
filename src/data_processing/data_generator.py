"""
Data Generator for Cryptocurrency Volatility Prediction
Creates synthetic cryptocurrency data for demonstration purposes
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_crypto_data(start_date='2020-01-01', end_date='2023-12-31', num_cryptos=50):
    """
    Generate synthetic cryptocurrency data
    
    Args:
        start_date (str): Start date for data generation
        end_date (str): End date for data generation
        num_cryptos (int): Number of cryptocurrencies to generate
    
    Returns:
        pd.DataFrame: Generated cryptocurrency data
    """
    
    # Cryptocurrency symbols
    crypto_symbols = [
        'BTC', 'ETH', 'BNB', 'ADA', 'SOL', 'DOT', 'DOGE', 'AVAX', 'MATIC', 'LINK',
        'UNI', 'LTC', 'BCH', 'XLM', 'VET', 'FIL', 'TRX', 'ETC', 'XMR', 'EOS',
        'ATOM', 'NEO', 'IOTA', 'DASH', 'ZEC', 'XTZ', 'ALGO', 'MANA', 'SAND', 'AXS',
        'GALA', 'ENJ', 'CHZ', 'HOT', 'BAT', 'ZRX', 'OMG', 'KNC', 'COMP', 'AAVE',
        'MKR', 'SNX', 'YFI', 'CRV', '1INCH', 'SUSHI', 'ALPHA', 'PERP', 'RUNE', 'THETA'
    ]
    
    # Generate date range
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    dates = pd.date_range(start=start, end=end, freq='D')
    
    data_list = []
    
    for symbol in crypto_symbols[:num_cryptos]:
        # Base price for each crypto (different starting points)
        base_price = random.uniform(0.01, 50000)
        
        for date in dates:
            # Generate OHLC data with realistic patterns
            # Add some randomness and trends
            trend = np.sin((date - start).days / 365 * 2 * np.pi) * 0.1
            volatility = 0.02 + abs(trend) * 0.05
            
            # Generate price movement
            price_change = np.random.normal(trend, volatility)
            open_price = base_price * (1 + price_change)
            
            # Generate high, low, close with realistic spreads
            daily_volatility = random.uniform(0.01, 0.08)
            high = open_price * (1 + random.uniform(0, daily_volatility))
            low = open_price * (1 - random.uniform(0, daily_volatility))
            close = open_price * (1 + np.random.normal(0, daily_volatility * 0.5))
            
            # Ensure high >= max(open, close) and low <= min(open, close)
            high = max(high, open_price, close)
            low = min(low, open_price, close)
            
            # Generate volume and market cap
            volume = random.uniform(1000000, 1000000000)
            market_cap = close * random.uniform(1000000, 10000000000)
            
            data_list.append({
                'date': date,
                'symbol': symbol,
                'open': round(open_price, 4),
                'high': round(high, 4),
                'low': round(low, 4),
                'close': round(close, 4),
                'volume': round(volume, 2),
                'market_cap': round(market_cap, 2)
            })
            
            # Update base price for next day
            base_price = close
    
    return pd.DataFrame(data_list)

def save_data_to_csv(df, filename='crypto_data.csv'):
    """Save generated data to CSV file"""
    df.to_csv(f'data/{filename}', index=False)
    print(f"Data saved to data/{filename}")
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Number of cryptocurrencies: {df['symbol'].nunique()}")

if __name__ == "__main__":
    # Generate data
    print("Generating cryptocurrency data...")
    crypto_data = generate_crypto_data()
    
    # Save to CSV
    save_data_to_csv(crypto_data)
    
    # Display sample data
    print("\nSample data:")
    print(crypto_data.head(10))
    
    # Display basic statistics
    print("\nBasic statistics:")
    print(crypto_data.describe())
