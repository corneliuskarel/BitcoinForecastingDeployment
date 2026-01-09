"""
Bitcoin AI Trading Dashboard - Data Fetcher
===========================================
Yahoo Finance integration for live BTC data

Author: Andrew Thesis
Date: January 2025
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import time
from pathlib import Path

from config import (
    YAHOO_CONFIG,
    DATA_PATHS,
    FEATURE_COLS
)

# ============================================================================
# YAHOO FINANCE INTEGRATION
# ============================================================================

def fetch_yahoo_finance(ticker='BTC-USD', period='1d', max_retries=3):
    """
    Fetch Bitcoin price data from Yahoo Finance
    
    Args:
        ticker: Trading pair symbol (default: BTC-USD)
        period: Data period (default: 1d for daily)
        max_retries: Number of retry attempts
    
    Returns:
        DataFrame with OHLCV data
    """
    
    for attempt in range(max_retries):
        try:
            # Fetch data using yfinance
            # Gunakan period yang lebih panjang untuk memastikan dapat data terbaru
            btc = yf.Ticker(ticker)
            df = btc.history(period='10d')  # Get last 10 days untuk memastikan data terbaru termasuk
            
            if df.empty:
                raise ValueError("No data returned from Yahoo Finance")
            
            # Reset index to get Date as column
            df = df.reset_index()
            
            # Standardize column names
            df = df.rename(columns={
                'Date': 'Date',
                'Close': 'Close',
                'Open': 'Open',
                'High': 'High',
                'Low': 'Low',
                'Volume': 'Volume'
            })
            
            # Convert Date to datetime
            df['Date'] = pd.to_datetime(df['Date']).dt.date
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Keep only necessary columns
            df = df[['Date', 'Close', 'Open', 'High', 'Low', 'Volume']]
            
            # Sort by date
            df = df.sort_values('Date').reset_index(drop=True)
            
            # Cache to file
            cache_path = DATA_PATHS['live_data_cache']
            cache_path.parent.mkdir(exist_ok=True)
            df.to_csv(cache_path, index=False)
            
            return df
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[WARNING] Yahoo Finance fetch attempt {attempt + 1} failed: {str(e)}")
                print(f"   Retrying in {YAHOO_CONFIG['retry_delay']} seconds...")
                time.sleep(YAHOO_CONFIG['retry_delay'])
            else:
                print(f"[ERROR] Failed to fetch Yahoo Finance data after {max_retries} attempts")
                raise e

def get_latest_price():
    """
    Get the latest Bitcoin price
    
    Returns:
        dict: {
            'price': float,
            'change_pct': float,
            'timestamp': datetime,
            'is_cached': bool
        }
    """
    
    try:
        # Try to fetch fresh data
        df = fetch_yahoo_finance()
        latest = df.iloc[-1]
        previous = df.iloc[-2] if len(df) > 1 else latest
        
        price_change_pct = ((latest['Close'] - previous['Close']) / previous['Close']) * 100
        
        return {
            'price': float(latest['Close']),
            'change_pct': float(price_change_pct),
            'timestamp': datetime.now(),
            'is_cached': False,
            'date': latest['Date']
        }
        
    except Exception as e:
        print(f"[WARNING] Could not fetch live price, using cached data: {str(e)}")
        
        # Fall back to cached data
        cache_path = DATA_PATHS['live_data_cache']
        if cache_path.exists():
            df = pd.read_csv(cache_path)
            df['Date'] = pd.to_datetime(df['Date'])
            latest = df.iloc[-1]
            previous = df.iloc[-2] if len(df) > 1 else latest
            
            price_change_pct = ((latest['Close'] - previous['Close']) / previous['Close']) * 100
            
            return {
                'price': float(latest['Close']),
                'change_pct': float(price_change_pct),
                'timestamp': datetime.now(),
                'is_cached': True,
                'date': latest['Date']
            }
        else:
            # No cached data available
            return {
                'price': None,
                'change_pct': None,
                'timestamp': datetime.now(),
                'is_cached': True,
                'date': None
            }

# ============================================================================
# DATA MERGING
# ============================================================================

def load_historical_data():
    """
    Load historical data from CSV files
    
    Returns:
        DataFrame with historical Bitcoin data + sentiment
    """
    
    try:
        # Load 2020-2024 data
        if not DATA_PATHS['historical_2020_2024'].exists():
            raise FileNotFoundError(f"File not found: {DATA_PATHS['historical_2020_2024']}")
        
        df_2020_2024 = pd.read_csv(DATA_PATHS['historical_2020_2024'])
        print(f"[DEBUG] Loaded 2020-2024 data: {len(df_2020_2024)} rows")
        
        # Load 2025 data
        if not DATA_PATHS['historical_2025'].exists():
            print(f"[WARNING] File not found: {DATA_PATHS['historical_2025']}, using only 2020-2024 data")
            df_2025 = pd.DataFrame()
        else:
            df_2025 = pd.read_csv(DATA_PATHS['historical_2025'])
            print(f"[DEBUG] Loaded 2025 data: {len(df_2025)} rows")
        
        # Parse dates sebelum combine - handle format yang berbeda
        # File 2020-2024 menggunakan format ISO (YYYY-MM-DD)
        df_2020_2024['Date'] = pd.to_datetime(df_2020_2024['Date'], errors='coerce')
        
        # File 2025 menggunakan format DD/MM/YYYY
        if not df_2025.empty:
            # Coba format DD/MM/YYYY dulu
            df_2025['Date'] = pd.to_datetime(df_2025['Date'], format='%d/%m/%Y', errors='coerce')
            # Jika masih ada yang None, coba format lain
            if df_2025['Date'].isna().any():
                df_2025['Date'] = pd.to_datetime(df_2025['Date'], errors='coerce')
        
        # Combine
        if df_2025.empty:
            df_all = df_2020_2024.copy()
        else:
            df_all = pd.concat([df_2020_2024, df_2025], ignore_index=True)
        
        # Pastikan semua tanggal sudah ter-parse dengan benar
        df_all['Date'] = pd.to_datetime(df_all['Date'], errors='coerce')
        
        # Drop rows dengan tanggal yang tidak valid
        df_all = df_all.dropna(subset=['Date']).reset_index(drop=True)
        
        # Debug: print info tentang data yang di-load
        print(f"[DEBUG] Total loaded data: {len(df_all)} rows")
        if len(df_all) > 0:
            print(f"[DEBUG] Date range: {df_all['Date'].min()} to {df_all['Date'].max()}")
            
            # Cek apakah ada data 2025
            df_2025_check = df_all[df_all['Date'].dt.year == 2025]
            if len(df_2025_check) > 0:
                print(f"[DEBUG] Found {len(df_2025_check)} rows with year 2025")
                print(f"[DEBUG] 2025 date range: {df_2025_check['Date'].min()} to {df_2025_check['Date'].max()}")
            else:
                print("[WARNING] No data found for year 2025!")
        
        # Cek kolom yang diperlukan
        required_cols = ['Date', 'Close', 'compound']
        missing_cols = [col for col in required_cols if col not in df_all.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Sort by date
        df_all = df_all.sort_values('Date').reset_index(drop=True)
        
        # Ensure required columns exist
        if 'log_close' not in df_all.columns:
            df_all['log_close'] = np.log(df_all['Close'])
        
        if 'log_return' not in df_all.columns:
            df_all['log_return'] = df_all['log_close'].diff()
        
        # Create lag features
        if 'compound_lag1' not in df_all.columns:
            df_all['compound_lag1'] = df_all['compound'].shift(1)
            df_all['compound_lag2'] = df_all['compound'].shift(2)
            df_all['compound_lag3'] = df_all['compound'].shift(3)
        
        # Drop NaN rows (tapi jangan drop semua jika masih ada data valid)
        initial_len = len(df_all)
        df_all = df_all.dropna(subset=['Close', 'compound', 'log_close']).reset_index(drop=True)
        if len(df_all) < initial_len:
            print(f"[WARNING] Dropped {initial_len - len(df_all)} rows with NaN values")
        
        if len(df_all) == 0:
            raise ValueError("No valid data after processing!")
        
        print(f"[DEBUG] Final dataset: {len(df_all)} rows")
        return df_all
        
    except Exception as e:
        print(f"[ERROR] Error loading historical data: {str(e)}")
        import traceback
        traceback.print_exc()
        raise e

def merge_historical_live(df_historical, df_live=None):
    """
    Merge historical data with live Yahoo Finance data
    
    Args:
        df_historical: Historical DataFrame
        df_live: Live DataFrame from Yahoo Finance (optional)
    
    Returns:
        Merged DataFrame
    """
    
    if df_live is None or df_live.empty:
        return df_historical
    
    try:
        # Get last date from historical data
        last_historical_date = df_historical['Date'].max()
        
        # Simpan last sentiment sebelum filter (untuk digunakan nanti)
        last_sentiment = df_historical['compound'].iloc[-1] if len(df_historical) > 0 else 0.0
        
        # Filter live data to only new dates (>= untuk memastikan data hari ini juga masuk)
        df_live['Date'] = pd.to_datetime(df_live['Date'])
        df_new = df_live[df_live['Date'] >= last_historical_date].copy()
        
        if df_new.empty:
            # No new data to merge
            return df_historical
        
        # Jika ada data dengan tanggal yang sama, gunakan yang dari live (lebih baru)
        # Hapus data historical yang overlap dengan live data
        df_historical_filtered = df_historical[df_historical['Date'] < last_historical_date].copy()
        
        # For new data, we need to estimate sentiment
        # Use last known sentiment as placeholder (bisa di-update nanti jika ada sentiment data)
        df_new['compound'] = last_sentiment
        
        # Create lag features - harus dihitung berdasarkan urutan yang benar
        # Gabungkan dengan historical terakhir untuk mendapatkan lag yang benar
        if len(df_historical_filtered) > 0:
            # Ambil beberapa baris terakhir dari historical untuk lag reference
            hist_tail = df_historical_filtered.tail(3).copy()
            # Gabungkan dengan data baru
            df_for_lag = pd.concat([hist_tail, df_new], ignore_index=True)
        else:
            # Jika tidak ada historical, gunakan data baru saja
            df_for_lag = df_new.copy()
            # Untuk baris pertama, gunakan last_sentiment sebagai lag
            if len(df_historical) > 0:
                # Ambil dari historical yang belum di-filter
                hist_for_lag = df_historical.tail(3).copy()
                df_for_lag = pd.concat([hist_for_lag, df_new], ignore_index=True)
        
        # Hitung lag features dengan benar (seperti di pg.py)
        df_for_lag['compound_lag1'] = df_for_lag['compound'].shift(1)
        df_for_lag['compound_lag2'] = df_for_lag['compound'].shift(2)
        df_for_lag['compound_lag3'] = df_for_lag['compound'].shift(3)
        
        # Ambil hanya bagian data baru dengan lag yang sudah dihitung
        df_new = df_for_lag.tail(len(df_new)).copy()
        
        # Calculate log features
        df_new['log_close'] = np.log(df_new['Close'])
        
        # Calculate log_return - harus dihitung berdasarkan baris sebelumnya
        # Gabungkan dulu untuk mendapatkan urutan yang benar
        if len(df_historical_filtered) > 0:
            df_temp = pd.concat([df_historical_filtered.tail(1), df_new], ignore_index=True)
        else:
            # Jika tidak ada historical, gunakan data baru saja dengan referensi pertama
            df_temp = df_new.copy()
            df_temp['log_return'] = df_temp['log_close'].diff()
            df_new['log_return'] = df_temp['log_return'].values
            # Merge langsung tanpa historical
            df_merged = df_new.copy()
            df_merged = df_merged.sort_values('Date').reset_index(drop=True)
            return df_merged
        
        df_temp['log_return'] = df_temp['log_close'].diff()
        
        # Ambil log_return untuk data baru saja
        df_new['log_return'] = df_temp['log_return'].iloc[1:].values
        
        # Merge
        df_merged = pd.concat([df_historical_filtered, df_new], ignore_index=True)
        df_merged = df_merged.sort_values('Date').reset_index(drop=True)
        
        # Remove duplicates (keep last) - ini memastikan data live menggantikan historical jika ada overlap
        df_merged = df_merged.drop_duplicates(subset=['Date'], keep='last')
        
        return df_merged
        
    except Exception as e:
        print(f"[WARNING] Error merging data: {str(e)}")
        return df_historical

def get_merged_dataset():
    """
    Load and merge all data sources
    
    Returns:
        Complete DataFrame with historical + live data
    """
    
    # Load historical data
    df_historical = load_historical_data()
    
    # Try to fetch live data
    try:
        df_live = fetch_yahoo_finance()
        df_merged = merge_historical_live(df_historical, df_live)
    except Exception as e:
        print(f"[WARNING] Could not fetch live data, using historical only: {str(e)}")
        df_merged = df_historical
    
    return df_merged

# ============================================================================
# PRICE CHANGE CALCULATION
# ============================================================================

def calculate_price_change(current_price, previous_price):
    """
    Calculate percentage price change
    
    Args:
        current_price: Current price
        previous_price: Previous price
    
    Returns:
        Percentage change
    """
    
    if previous_price == 0:
        return 0.0
    
    return ((current_price - previous_price) / previous_price) * 100

def get_price_history(days=7):
    """
    Get price history for last N days
    
    Args:
        days: Number of days to retrieve
    
    Returns:
        DataFrame with price history
    """
    
    try:
        df = get_merged_dataset()
        
        # Get last N days
        df_recent = df.tail(days).copy()
        
        return df_recent[['Date', 'Close', 'compound']]
        
    except Exception as e:
        print(f"[ERROR] Error getting price history: {str(e)}")
        return pd.DataFrame()

# ============================================================================
# MARKET STATUS
# ============================================================================

def is_market_open():
    """
    Check if cryptocurrency market is open
    (Crypto markets are 24/7, always return True)
    
    Returns:
        bool: Always True for crypto
    """
    return True

def get_market_status():
    """
    Get current market status
    
    Returns:
        dict with market information
    """
    
    latest_price_info = get_latest_price()
    
    return {
        'is_open': True,  # Crypto 24/7
        'current_price': latest_price_info['price'],
        'change_pct': latest_price_info['change_pct'],
        'last_update': latest_price_info['timestamp'],
        'is_cached': latest_price_info['is_cached']
    }

# ============================================================================
# DATA VALIDATION
# ============================================================================

def validate_data(df):
    """
    Validate DataFrame has required columns
    
    Args:
        df: DataFrame to validate
    
    Returns:
        bool: True if valid, False otherwise
    """
    
    required_columns = [
        'Date', 'Close', 'compound',
        'compound_lag1', 'compound_lag2', 'compound_lag3',
        'log_close', 'log_return'
    ]
    
    missing = [col for col in required_columns if col not in df.columns]
    
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        return False
    
    # Check for NaN values
    if df[required_columns].isnull().any().any():
        print("[WARNING] DataFrame contains NaN values")
        # Still return True, just warn
    
    return True

# ============================================================================
# CACHE MANAGEMENT
# ============================================================================

def clear_live_data_cache():
    """Clear cached live data file"""
    
    cache_path = DATA_PATHS['live_data_cache']
    if cache_path.exists():
        cache_path.unlink()
        print("[OK] Live data cache cleared")

def get_cache_age():
    """
    Get age of cached live data in seconds
    
    Returns:
        int: Age in seconds, or None if no cache
    """
    
    cache_path = DATA_PATHS['live_data_cache']
    if not cache_path.exists():
        return None
    
    cache_time = datetime.fromtimestamp(cache_path.stat().st_mtime)
    age = (datetime.now() - cache_time).total_seconds()
    
    return age

def should_refresh_cache(ttl=3600):
    """
    Check if cache should be refreshed
    
    Args:
        ttl: Time-to-live in seconds (default: 1 hour)
    
    Returns:
        bool: True if cache should be refreshed
    """
    
    age = get_cache_age()
    
    if age is None:
        return True  # No cache, refresh
    
    return age > ttl

# ============================================================================
# TESTING FUNCTIONS
# ============================================================================

def test_yahoo_connection():
    """
    Test Yahoo Finance connection
    
    Returns:
        bool: True if connection successful
    """
    
    try:
        df = fetch_yahoo_finance()
        if df.empty:
            print("[ERROR] Yahoo Finance returned empty data")
            return False
        
        print(f"[OK] Yahoo Finance connection successful")
        print(f"   Latest price: ${df['Close'].iloc[-1]:,.2f}")
        print(f"   Data points: {len(df)}")
        return True
        
    except Exception as e:
        print(f"[ERROR] Yahoo Finance connection failed: {str(e)}")
        return False

def test_data_pipeline():
    """
    Test entire data pipeline
    
    Returns:
        bool: True if all tests pass
    """
    
    print("\n" + "="*60)
    print("Testing Data Pipeline")
    print("="*60)
    
    # Test 1: Yahoo Finance
    print("\n1. Testing Yahoo Finance connection...")
    if not test_yahoo_connection():
        return False
    
    # Test 2: Historical data
    print("\n2. Testing historical data loading...")
    try:
        df_hist = load_historical_data()
        print(f"[OK] Historical data loaded: {len(df_hist)} rows")
        print(f"   Date range: {df_hist['Date'].min()} to {df_hist['Date'].max()}")
    except Exception as e:
        print(f"[ERROR] Historical data loading failed: {str(e)}")
        return False
    
    # Test 3: Data merging
    print("\n3. Testing data merging...")
    try:
        df_merged = get_merged_dataset()
        print(f"[OK] Data merged: {len(df_merged)} rows")
        print(f"   Date range: {df_merged['Date'].min()} to {df_merged['Date'].max()}")
    except Exception as e:
        print(f"[ERROR] Data merging failed: {str(e)}")
        return False
    
    # Test 4: Data validation
    print("\n4. Testing data validation...")
    if validate_data(df_merged):
        print("[OK] Data validation passed")
    else:
        print("[ERROR] Data validation failed")
        return False
    
    # Test 5: Latest price
    print("\n5. Testing latest price retrieval...")
    try:
        price_info = get_latest_price()
        print(f"[OK] Latest price: ${price_info['price']:,.2f}")
        print(f"   Change: {price_info['change_pct']:+.2f}%")
        print(f"   Cached: {price_info['is_cached']}")
    except Exception as e:
        print(f"[ERROR] Latest price retrieval failed: {str(e)}")
        return False
    
    print("\n" + "="*60)
    print("[OK] All data pipeline tests passed!")
    print("="*60)
    
    return True

# ============================================================================
# MAIN (for testing)
# ============================================================================

if __name__ == "__main__":
    test_data_pipeline()