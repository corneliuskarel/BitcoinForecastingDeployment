"""
Bitcoin AI Trading Dashboard - PG Predictor
===========================================
Menggunakan fungsi training dari pg.py langsung untuk mendapatkan prediksi yang sama
"""

import sys
import warnings
warnings.simplefilter('ignore')
import logging
logging.getLogger('statsmodels').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# Import fungsi dari pg.py
# Note: Pastikan pg.py ada di path yang sama
try:
    from pg import (
        load_datasets, split_data, walk_forward_sarimax, walk_forward_lstm,
        create_features
    )
except ImportError:
    # Jika import gagal, coba import langsung dari file
    import pg
    load_datasets = pg.load_datasets
    split_data = pg.split_data
    walk_forward_sarimax = pg.walk_forward_sarimax
    walk_forward_lstm = pg.walk_forward_lstm
    create_features = pg.create_features

# ============================================================================
# PREDICTOR USING PG.PY FUNCTIONS
# ============================================================================

def get_pg_predictions(selected_models, forecast_days=30, progress_callback=None):
    """
    Generate predictions menggunakan fungsi training dari pg.py
    
    Args:
        selected_models: List of model names ['SARIMAX', 'ARIMAX', 'LSTM']
        forecast_days: Number of days to forecast (akan menggunakan data 2025 yang ada)
        progress_callback: Optional callback function(progress, status) untuk update progress
    
    Returns:
        dict: {
            'sarimax': predictions_array,
            'arimax': predictions_array,
            'lstm': predictions_array,
            'dates_2025': dates_array,
            'actual_2025': actual_prices_array
        }
    """
    
    if progress_callback:
        progress_callback(0.05, "⏳ Please wait, you are in queue...")
    
    print("[INFO] Loading datasets using pg.py functions...")
    
    # Load datasets (sama seperti di pg.py)
    df_raw_2020_2024, df_raw_2025 = load_datasets()
    
    if progress_callback:
        progress_callback(0.15, "⏳ Please wait, you are in queue...")
    
    # Split data (sama seperti di pg.py)
    train, val, test = split_data(df_raw_2020_2024)
    
    print(f"[INFO] Data loaded - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}, 2025: {len(df_raw_2025)}")
    
    # Configuration (sama seperti di pg.py)
    exog_cols = ['compound', 'compound_lag1', 'compound_lag2', 'compound_lag3']
    
    best_arimax_order = (1, 1, 1)
    best_arimax_refit = 1
    
    best_sarimax_order = (1, 1, 0)
    best_sarimax_seasonal = (0, 0, 0, 7)
    best_sarimax_refit = 1
    
    best_lstm_refit = 1
    
    # Get last date from historical data (2020-2024)
    last_historical_date = pd.Timestamp(df_raw_2020_2024['Date'].max())
    
    # Generate forecast dates mulai dari SETELAH tanggal terakhir historical data
    forecast_dates = []
    for i in range(forecast_days):
        forecast_date = last_historical_date + pd.Timedelta(days=i+1)
        forecast_dates.append(forecast_date)
    
    results = {}
    results['dates_2025'] = np.array(forecast_dates)  # Forecast dates untuk masa depan
    results['actual_2025'] = np.full(len(forecast_dates), np.nan)  # Tidak ada actual untuk future
    
    # Check if any forecast dates overlap with df_raw_2025 (data yang sudah terjadi)
    # Jika ada overlap, gunakan actual price dari df_raw_2025
    if len(df_raw_2025) > 0:
        df_raw_2025['Date'] = pd.to_datetime(df_raw_2025['Date'])
        for i, forecast_date in enumerate(forecast_dates):
            forecast_date_ts = pd.Timestamp(forecast_date)
            # Cek apakah tanggal ini ada di df_raw_2025
            matching = df_raw_2025[df_raw_2025['Date'] == forecast_date_ts]
            if len(matching) > 0:
                results['actual_2025'][i] = matching['Close'].iloc[0]
    
    actual_forecast_days = forecast_days
    
    # Buat df_forecast sekali untuk semua model
    # Gunakan last known values untuk exog features
    last_row = df_raw_2020_2024.iloc[-1] if len(df_raw_2020_2024) > 0 else None
    
    df_forecast_data = []
    for i, forecast_date in enumerate(forecast_dates):
        # Cek apakah tanggal ini ada di df_raw_2025 (data yang sudah terjadi)
        forecast_date_ts = pd.Timestamp(forecast_date)
        matching_2025 = df_raw_2025[df_raw_2025['Date'] == forecast_date_ts] if len(df_raw_2025) > 0 else pd.DataFrame()
        
        if len(matching_2025) > 0:
            # Gunakan data dari df_raw_2025 jika ada
            row = matching_2025.iloc[0].copy()
            row['Date'] = forecast_date_ts
        else:
            # Untuk future dates, gunakan last known values
            if last_row is not None:
                row = {
                    'Date': forecast_date_ts,
                    'Close': np.nan,
                    'compound': last_row['compound'],
                    'compound_lag1': last_row['compound'],
                    'compound_lag2': last_row['compound_lag1'] if 'compound_lag1' in last_row else last_row['compound'],
                    'compound_lag3': last_row['compound_lag2'] if 'compound_lag2' in last_row else last_row['compound'],
                }
                # Tambahkan kolom lain yang diperlukan
                if 'log_close' in df_raw_2020_2024.columns:
                    row['log_close'] = np.nan
                if 'log_return' in df_raw_2020_2024.columns:
                    row['log_return'] = np.nan
            else:
                row = {
                    'Date': forecast_date_ts,
                    'Close': np.nan,
                    'compound': 0.0,
                    'compound_lag1': 0.0,
                    'compound_lag2': 0.0,
                    'compound_lag3': 0.0,
                    'log_close': np.nan,
                    'log_return': np.nan,
                }
        
        df_forecast_data.append(row)
    
    df_forecast = pd.DataFrame(df_forecast_data)
    # Pastikan kolom yang diperlukan ada
    if 'log_close' not in df_forecast.columns:
        if 'Close' in df_forecast.columns:
            df_forecast['log_close'] = np.log(df_forecast['Close'].replace(0, np.nan))
        else:
            df_forecast['log_close'] = np.nan
    if 'log_return' not in df_forecast.columns:
        df_forecast['log_return'] = df_forecast['log_close'].diff() if 'log_close' in df_forecast.columns else np.nan
    
    # Calculate progress steps
    num_models = len(selected_models)
    progress_per_model = 0.7 / num_models if num_models > 0 else 0.7
    current_progress = 0.2
    
    # SARIMAX
    if 'SARIMAX' in selected_models:
        if progress_callback:
            progress_callback(current_progress, "⏳ Please wait, you are in queue...")
        print("[INFO] Generating SARIMAX predictions...")
        try:
            # Create progress callback for SARIMAX
            def sarimax_progress(prog, status):
                """Map SARIMAX internal progress to overall progress"""
                # SARIMAX takes 0-95% of its allocated progress
                mapped_progress = current_progress + (prog * progress_per_model * 0.95)
                if progress_callback:
                    progress_callback(mapped_progress, status)
            
            result_sarimax = walk_forward_sarimax(
                train, val, test, df_forecast,
                target_col='log_close',
                exog_cols=exog_cols,
                order=best_sarimax_order,
                seasonal_order=best_sarimax_seasonal,
                refit_window=best_sarimax_refit,
                scaler=RobustScaler(quantile_range=(10.0, 90.0)),
                progress_callback=sarimax_progress
            )
            
            # Ambil prediksi untuk forecast dates (sudah dalam bentuk price karena sudah di-exp)
            pred_2025 = result_sarimax['pred_2025']
            results['sarimax'] = pred_2025[:actual_forecast_days]
            print(f"[OK] SARIMAX: {len(results['sarimax'])} predictions")
            current_progress += progress_per_model
            if progress_callback:
                progress_callback(current_progress, "✅ SARIMAX completed")
        except Exception as e:
            print(f"[ERROR] SARIMAX failed: {str(e)}")
            import traceback
            traceback.print_exc()
            results['sarimax'] = np.full(actual_forecast_days, np.nan)
            current_progress += progress_per_model
    
    # ARIMAX
    if 'ARIMAX' in selected_models:
        if progress_callback:
            progress_callback(current_progress, "⏳ Please wait, you are in queue...")
        print("[INFO] Generating ARIMAX predictions...")
        try:
            # Create progress callback for ARIMAX
            def arimax_progress(prog, status):
                """Map ARIMAX internal progress to overall progress"""
                mapped_progress = current_progress + (prog * progress_per_model * 0.95)
                if progress_callback:
                    progress_callback(mapped_progress, status)
            
            result_arimax = walk_forward_sarimax(
                train, val, test, df_raw_2025,
                target_col='log_close',
                exog_cols=exog_cols,
                order=best_arimax_order,
                seasonal_order=None,
                refit_window=best_arimax_refit,
                scaler=RobustScaler(quantile_range=(10.0, 90.0)),
                progress_callback=arimax_progress
            )
            
            # Ambil prediksi 2025 (sudah dalam bentuk price karena sudah di-exp)
            pred_2025 = result_arimax['pred_2025']
            results['arimax'] = pred_2025[:actual_forecast_days]
            print(f"[OK] ARIMAX: {len(results['arimax'])} predictions")
            current_progress += progress_per_model
            if progress_callback:
                progress_callback(current_progress, "✅ ARIMAX completed")
        except Exception as e:
            print(f"[ERROR] ARIMAX failed: {str(e)}")
            import traceback
            traceback.print_exc()
            results['arimax'] = np.full(actual_forecast_days, np.nan)
            current_progress += progress_per_model
    
    # LSTM
    if 'LSTM' in selected_models:
        if progress_callback:
            progress_callback(current_progress, "⏳ Please wait, you are in queue...")
        print("[INFO] Generating LSTM predictions...")
        try:
            # Create progress callback for LSTM
            def lstm_progress(prog, status):
                """Map LSTM internal progress to overall progress"""
                mapped_progress = current_progress + (prog * progress_per_model * 0.95)
                if progress_callback:
                    progress_callback(mapped_progress, status)
            
            lstm_features = ['log_close'] + exog_cols
            
            # Untuk LSTM, perlu kolom log_return juga
            if 'log_return' not in df_forecast.columns:
                df_forecast['log_return'] = df_forecast['log_close'].diff() if 'log_close' in df_forecast.columns else np.nan
            
            result_lstm = walk_forward_lstm(
                train, val, test, df_forecast,
                target_col='log_return',
                feature_cols=lstm_features,
                refit_window=best_lstm_refit,
                sequence_length=21,
                device='cpu',
                progress_callback=lstm_progress
            )
            
            # Ambil prediksi untuk forecast dates (sudah dalam bentuk price)
            pred_2025 = result_lstm['pred_2025']
            results['lstm'] = pred_2025[:actual_forecast_days]
            print(f"[OK] LSTM: {len(results['lstm'])} predictions")
            current_progress += progress_per_model
            if progress_callback:
                progress_callback(current_progress, "✅ LSTM completed")
        except Exception as e:
            print(f"[ERROR] LSTM failed: {str(e)}")
            import traceback
            traceback.print_exc()
            results['lstm'] = np.full(actual_forecast_days, np.nan)
            current_progress += progress_per_model
    
    if progress_callback:
        progress_callback(0.95, "⏳ Please wait, you are in queue...")
    
    # Trim dates dan actual sesuai forecast_days
    results['dates_2025'] = results['dates_2025'][:actual_forecast_days]
    results['actual_2025'] = results['actual_2025'][:actual_forecast_days]
    
    return results

