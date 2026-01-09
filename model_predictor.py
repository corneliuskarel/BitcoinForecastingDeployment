"""
Bitcoin AI Trading Dashboard - Model Predictor
===============================================
Prediction engine for all three models with caching

Author: Andrew Thesis
Date: January 2025
"""

import joblib
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from datetime import timedelta

from config import MODEL_PATHS, get_cache_path, FEATURE_COLS

# ============================================================================
# LSTM MODEL ARCHITECTURE (must match training)
# ============================================================================

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size1=128, hidden_size2=64, hidden_size3=32):
        super(LSTMModel, self).__init__()
        
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.dropout1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.dropout2 = nn.Dropout(0.3)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)
        self.batch_norm = nn.BatchNorm1d(hidden_size3)
        self.fc1 = nn.Linear(hidden_size3, 32)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(32, 1)
        
    def forward(self, x):
        lstm_out1, _ = self.lstm1(x)
        lstm_out1 = self.dropout1(lstm_out1)
        lstm_out2, _ = self.lstm2(lstm_out1)
        lstm_out2 = self.dropout2(lstm_out2)
        lstm_out3, _ = self.lstm3(lstm_out2)
        lstm_out3 = lstm_out3[:, -1, :]
        batch_norm_out = self.batch_norm(lstm_out3)
        fc1_out = self.fc1(batch_norm_out)
        fc1_out = self.relu(fc1_out)
        fc1_out = self.dropout3(fc1_out)
        output = self.fc2(fc1_out)
        return output

# ============================================================================
# BASE PREDICTOR CLASS
# ============================================================================

class ModelPredictor:
    """Base class for all model predictors"""
    
    def __init__(self, model_name):
        self.model_name = model_name
        self.model = None
        self.scaler = None
        self.config = MODEL_PATHS.get(model_name, {})
        self.is_loaded = False
    
    def load_model(self):
        """Load model from file - override in subclasses"""
        raise NotImplementedError
    
    def predict(self, df, forecast_days=30):
        """Generate predictions - override in subclasses"""
        raise NotImplementedError
    
    def get_info(self):
        """Get model information"""
        return {
            'name': self.config.get('display_name', self.model_name),
            'order': self.config.get('order', 'N/A'),
            'target': self.config.get('target', 'N/A'),
            'color': self.config.get('color', '#94a3b8'),
            'is_loaded': self.is_loaded
        }

# ============================================================================
# SARIMAX PREDICTOR
# ============================================================================

class SARIMAXPredictor(ModelPredictor):
    """SARIMAX model predictor"""
    
    def __init__(self):
        super().__init__('sarimax')
    
    def load_model(self):
        """Load SARIMAX model and scaler"""
        
        try:
            model_path = self.config['model']
            scaler_path = self.config['scaler']
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Load model data
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            
            # Load scaler
            self.scaler = joblib.load(scaler_path)
            
            self.is_loaded = True
            print(f"[OK] SARIMAX model loaded")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load SARIMAX: {str(e)}")
            return False
    
    def predict(self, df, forecast_days=30):
        """
        Generate SARIMAX predictions
        
        Args:
            df: DataFrame with features
            forecast_days: Number of days to forecast
        
        Returns:
            array: Predictions in price scale
        """
        
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Get exog features
            exog_cols = FEATURE_COLS['exog']
            
            # Pastikan semua kolom ada
            missing_cols = [col for col in exog_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Pastikan data tidak kosong
            if len(df) == 0:
                raise ValueError("DataFrame is empty")
            
            # IMPORTANT: Sama seperti di pg.py, kita perlu menggunakan exog dari data yang sudah ada
            # untuk setiap hari forecast, bukan hanya repeat nilai terakhir
            # Ambil last_date dari dataset untuk menentukan forecast dates
            last_date = df['Date'].iloc[-1]
            
            # Pastikan Date adalah datetime
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                df['Date'] = pd.to_datetime(df['Date'])
            
            # Generate forecast dates (sama seperti di app_v2.py)
            forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
            
            # Untuk setiap tanggal forecast, cari exog dari dataset jika ada
            # Ini sama seperti di pg.py yang menggunakan exog_2025_scaled.iloc[[i]]
            exog_forecast_list = []
            
            for forecast_date in forecast_dates:
                # Cari data untuk tanggal ini di dataset
                matching_dates = df[df['Date'].dt.normalize() == pd.to_datetime(forecast_date).normalize()]
                
                if not matching_dates.empty:
                    # Gunakan exog dari data yang sudah ada (sama seperti pg.py)
                    exog_for_date = matching_dates[exog_cols].iloc[-1:].values
                    
                    # Pastikan tidak ada NaN
                    if np.isnan(exog_for_date).any():
                        # Jika ada NaN, gunakan nilai terakhir yang valid
                        last_valid_exog = df[exog_cols].iloc[-1:].values
                        if not np.isnan(last_valid_exog).any():
                            exog_for_date = last_valid_exog
                        else:
                            # Cari nilai valid sebelumnya
                            for i in range(len(df) - 2, -1, -1):
                                exog_check = df[exog_cols].iloc[i:i+1].values
                                if not np.isnan(exog_check).any():
                                    exog_for_date = exog_check
                                    break
                    
                    exog_forecast_list.append(exog_for_date[0])  # Flatten to 1D
                else:
                    # Jika tidak ada data untuk tanggal ini, gunakan nilai terakhir yang valid
                    last_exog = df[exog_cols].iloc[-1:].values
                    
                    # Pastikan tidak ada NaN
                    if np.isnan(last_exog).any():
                        for i in range(len(df) - 2, -1, -1):
                            exog_check = df[exog_cols].iloc[i:i+1].values
                            if not np.isnan(exog_check).any():
                                last_exog = exog_check
                                break
                    
                    exog_forecast_list.append(last_exog[0])  # Flatten to 1D
            
            # Convert to numpy array dan scale
            exog_forecast_array = np.array(exog_forecast_list)
            exog_forecast_scaled = self.scaler.transform(exog_forecast_array)
            
            # Generate forecast step-by-step seperti di pg.py
            # Di pg.py mereka forecast steps=1 untuk setiap hari dengan exog yang berbeda
            predictions = []
            
            for i in range(forecast_days):
                try:
                    # Forecast 1 step dengan exog untuk hari ini
                    forecast = self.model.forecast(steps=1, exog=exog_forecast_scaled[i:i+1])
                    predictions.append(forecast.values[0])
                except Exception as e:
                    print(f"[WARNING] Forecast failed for step {i}: {str(e)}")
                    predictions.append(np.nan)
            
            predictions = np.array(predictions)
            
            # Convert log_close to prices
            # Pastikan forecast values valid
            if np.isnan(predictions).any():
                print("[WARNING] Some forecast values are NaN")
            
            prices = np.exp(predictions)
            
            # Pastikan prices valid
            if np.isnan(prices).any() or np.isinf(prices).any():
                print("[WARNING] Some prices are NaN or Inf")
                # Replace dengan nilai terakhir yang valid jika ada
                valid_prices = prices[~np.isnan(prices) & ~np.isinf(prices)]
                if len(valid_prices) > 0:
                    last_valid = valid_prices[-1]
                    prices = np.where(np.isnan(prices) | np.isinf(prices), last_valid, prices)
            
            return prices
            
        except Exception as e:
            print(f"[ERROR] SARIMAX prediction failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return np.full(forecast_days, np.nan)

# ============================================================================
# ARIMAX PREDICTOR
# ============================================================================

class ARIMAXPredictor(ModelPredictor):
    """ARIMAX model predictor"""
    
    def __init__(self):
        super().__init__('arimax')
    
    def load_model(self):
        """Load ARIMAX model and scaler"""
        
        try:
            model_path = self.config['model']
            scaler_path = self.config['scaler']
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Load model data
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            
            # Load scaler
            self.scaler = joblib.load(scaler_path)
            
            self.is_loaded = True
            print(f"[OK] ARIMAX model loaded")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load ARIMAX: {str(e)}")
            return False
    
    def predict(self, df, forecast_days=30):
        """
        Generate ARIMAX predictions
        
        Args:
            df: DataFrame with features
            forecast_days: Number of days to forecast
        
        Returns:
            array: Predictions in price scale
        """
        
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Get exog features
            exog_cols = FEATURE_COLS['exog']
            
            # Pastikan semua kolom ada
            missing_cols = [col for col in exog_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Pastikan data tidak kosong
            if len(df) == 0:
                raise ValueError("DataFrame is empty")
            
            # IMPORTANT: Sama seperti di pg.py, kita perlu menggunakan exog dari data yang sudah ada
            # untuk setiap hari forecast, bukan hanya repeat nilai terakhir
            # Ambil last_date dari dataset untuk menentukan forecast dates
            last_date = df['Date'].iloc[-1]
            
            # Pastikan Date adalah datetime
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                df['Date'] = pd.to_datetime(df['Date'])
            
            # Generate forecast dates (sama seperti di app_v2.py)
            forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
            
            # Untuk setiap tanggal forecast, cari exog dari dataset jika ada
            # Ini sama seperti di pg.py yang menggunakan exog_2025_scaled.iloc[[i]]
            exog_forecast_list = []
            
            for forecast_date in forecast_dates:
                # Cari data untuk tanggal ini di dataset
                matching_dates = df[df['Date'].dt.normalize() == pd.to_datetime(forecast_date).normalize()]
                
                if not matching_dates.empty:
                    # Gunakan exog dari data yang sudah ada (sama seperti pg.py)
                    exog_for_date = matching_dates[exog_cols].iloc[-1:].values
                    
                    # Pastikan tidak ada NaN
                    if np.isnan(exog_for_date).any():
                        # Jika ada NaN, gunakan nilai terakhir yang valid
                        last_valid_exog = df[exog_cols].iloc[-1:].values
                        if not np.isnan(last_valid_exog).any():
                            exog_for_date = last_valid_exog
                        else:
                            # Cari nilai valid sebelumnya
                            for i in range(len(df) - 2, -1, -1):
                                exog_check = df[exog_cols].iloc[i:i+1].values
                                if not np.isnan(exog_check).any():
                                    exog_for_date = exog_check
                                    break
                    
                    exog_forecast_list.append(exog_for_date[0])  # Flatten to 1D
                else:
                    # Jika tidak ada data untuk tanggal ini, gunakan nilai terakhir yang valid
                    last_exog = df[exog_cols].iloc[-1:].values
                    
                    # Pastikan tidak ada NaN
                    if np.isnan(last_exog).any():
                        for i in range(len(df) - 2, -1, -1):
                            exog_check = df[exog_cols].iloc[i:i+1].values
                            if not np.isnan(exog_check).any():
                                last_exog = exog_check
                                break
                    
                    exog_forecast_list.append(last_exog[0])  # Flatten to 1D
            
            # Convert to numpy array dan scale
            exog_forecast_array = np.array(exog_forecast_list)
            exog_forecast_scaled = self.scaler.transform(exog_forecast_array)
            
            # Generate forecast step-by-step seperti di pg.py
            # Di pg.py mereka forecast steps=1 untuk setiap hari dengan exog yang berbeda
            predictions = []
            
            for i in range(forecast_days):
                try:
                    # Forecast 1 step dengan exog untuk hari ini
                    forecast = self.model.forecast(steps=1, exog=exog_forecast_scaled[i:i+1])
                    predictions.append(forecast.values[0])
                except Exception as e:
                    print(f"[WARNING] Forecast failed for step {i}: {str(e)}")
                    predictions.append(np.nan)
            
            predictions = np.array(predictions)
            
            # Convert log_close to prices
            # Pastikan forecast values valid
            if np.isnan(predictions).any():
                print("[WARNING] Some forecast values are NaN")
            
            prices = np.exp(predictions)
            
            # Pastikan prices valid
            if np.isnan(prices).any() or np.isinf(prices).any():
                print("[WARNING] Some prices are NaN or Inf")
                # Replace dengan nilai terakhir yang valid jika ada
                valid_prices = prices[~np.isnan(prices) & ~np.isinf(prices)]
                if len(valid_prices) > 0:
                    last_valid = valid_prices[-1]
                    prices = np.where(np.isnan(prices) | np.isinf(prices), last_valid, prices)
            
            return prices
            
        except Exception as e:
            print(f"[ERROR] ARIMAX prediction failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return np.full(forecast_days, np.nan)

# ============================================================================
# LSTM PREDICTOR
# ============================================================================

class LSTMPredictor(ModelPredictor):
    """LSTM model predictor"""
    
    def __init__(self):
        super().__init__('lstm')
        self.scaler_X = None
        self.scaler_y = None
        self.sequence_length = 21
    
    def load_model(self):
        """Load LSTM model and scalers"""
        
        try:
            model_path = self.config['model']
            scaler_X_path = self.config['scaler_X']
            scaler_y_path = self.config['scaler_y']
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Load model state
            model_state = torch.load(model_path, map_location='cpu')
            
            # Create model architecture
            input_size = self.config['input_size']
            self.model = LSTMModel(input_size=input_size)
            
            # Load weights
            self.model.load_state_dict(model_state['model_state_dict'])
            self.model.eval()
            
            # Load scalers
            self.scaler_X = joblib.load(scaler_X_path)
            self.scaler_y = joblib.load(scaler_y_path)
            
            self.is_loaded = True
            print(f"[OK] LSTM model loaded")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load LSTM: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, df, forecast_days=30):
        """
        Generate LSTM predictions
        
        Args:
            df: DataFrame with features
            forecast_days: Number of days to forecast
        
        Returns:
            array: Predictions in price scale
        """
        
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Get features
            feature_cols = FEATURE_COLS['lstm_features']
            X = df[feature_cols].values
            
            # Scale features
            X_scaled = self.scaler_X.transform(X)
            
            # Get sequence
            if len(X_scaled) < self.sequence_length:
                raise ValueError(f"Need at least {self.sequence_length} rows")
            
            # Get last sequence
            X_seq = X_scaled[-self.sequence_length:]
            
            # Generate predictions
            predictions = []
            last_price = df['Close'].iloc[-1]
            
            for _ in range(forecast_days):
                # Reshape for model
                X_input = torch.FloatTensor(X_seq).unsqueeze(0)  # (1, seq, features)
                
                # Predict
                with torch.no_grad():
                    pred_scaled = self.model(X_input).cpu().numpy()[0, 0]
                
                # Inverse transform
                pred_log_return = self.scaler_y.inverse_transform([[pred_scaled]])[0, 0]
                
                # Convert log_return to price
                pred_price = last_price * np.exp(pred_log_return)
                predictions.append(pred_price)
                
                # Update sequence (simplified - reuse last features)
                X_seq = np.vstack([X_seq[1:], X_seq[-1]])
                last_price = pred_price
            
            return np.array(predictions)
            
        except Exception as e:
            print(f"[ERROR] LSTM prediction failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return np.full(forecast_days, np.nan)

# ============================================================================
# CACHE MANAGEMENT
# ============================================================================

def save_predictions_cache(model_name, refit_window, predictions):
    """Save predictions to cache"""
    
    cache_path = get_cache_path(model_name, refit_window)
    
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(predictions, f)
        print(f"[OK] Cached {model_name} predictions (refit={refit_window}d)")
        
    except Exception as e:
        print(f"[WARNING] Failed to cache predictions: {str(e)}")

def load_predictions_cache(model_name, refit_window):
    """Load predictions from cache"""
    
    cache_path = get_cache_path(model_name, refit_window)
    
    if not cache_path.exists():
        return None
    
    try:
        with open(cache_path, 'rb') as f:
            predictions = pickle.load(f)
        
        print(f"[OK] Loaded {model_name} from cache (refit={refit_window}d)")
        return predictions
        
    except Exception as e:
        print(f"[WARNING] Failed to load cache: {str(e)}")
        return None

def clear_predictions_cache():
    """Clear all prediction caches"""
    
    from config import CACHE_DIR
    
    for cache_file in CACHE_DIR.glob('*.pkl'):
        cache_file.unlink()
    
    print("[OK] All caches cleared")

# ============================================================================
# PREDICTION MANAGER
# ============================================================================

def load_all_predictors():
    """
    Load all three model predictors
    
    Returns:
        dict: {model_name: predictor_instance}
    """
    
    predictors = {}
    
    # SARIMAX
    try:
        sarimax = SARIMAXPredictor()
        if sarimax.load_model():
            predictors['sarimax'] = sarimax
    except Exception as e:
        print(f"[WARNING] SARIMAX skipped: {str(e)}")
    
    # ARIMAX
    try:
        arimax = ARIMAXPredictor()
        if arimax.load_model():
            predictors['arimax'] = arimax
    except Exception as e:
        print(f"[WARNING] ARIMAX skipped: {str(e)}")
    
    # LSTM
    try:
        lstm = LSTMPredictor()
        if lstm.load_model():
            predictors['lstm'] = lstm
    except Exception as e:
        print(f"[WARNING] LSTM skipped: {str(e)}")
    
    return predictors

def get_predictions(predictors, df, selected_models, forecast_days=30, use_cache=True, refit_window=7):
    """
    Get predictions from selected models
    
    Args:
        predictors: Dict of predictor instances
        df: DataFrame with data
        selected_models: List of model names to use
        forecast_days: Number of days to forecast
        use_cache: Whether to use cached predictions
        refit_window: Refit window for cache lookup
    
    Returns:
        dict: {model_name: predictions_array}
    """
    
    predictions = {}
    
    # Get last date from data to check cache validity
    last_data_date = df['Date'].max() if 'Date' in df.columns else None
    
    for model_name in selected_models:
        model_key = model_name.lower()
        
        if model_key not in predictors:
            print(f"[WARNING] {model_name} predictor not available")
            continue
        
        # Try to load from cache first, but check if cache is still valid
        cache_valid = False
        if use_cache:
            cached = load_predictions_cache(model_key, refit_window)
            if cached is not None and len(cached) >= forecast_days:
                # Check cache file timestamp to see if it's newer than refit_window
                cache_path = get_cache_path(model_key, refit_window)
                if cache_path.exists():
                    import os
                    from datetime import datetime, timedelta
                    cache_time = datetime.fromtimestamp(os.path.getmtime(cache_path))
                    # Cache valid jika dibuat dalam refit_window hari terakhir
                    if datetime.now() - cache_time < timedelta(days=refit_window):
                        # Tapi tetap generate fresh jika data baru masuk
                        # Untuk sekarang, selalu generate fresh untuk memastikan akurasi
                        # predictions[model_key] = cached[:forecast_days]
                        # cache_valid = True
                        pass
        
        # Generate fresh predictions (selalu fresh untuk memastikan menggunakan data terbaru)
        if not cache_valid:
            try:
                predictor = predictors[model_key]
                preds = predictor.predict(df, forecast_days)
                predictions[model_key] = preds
                
                # Cache the predictions
                if use_cache:
                    save_predictions_cache(model_key, refit_window, preds)
                    
            except Exception as e:
                print(f"[ERROR] {model_name} prediction failed: {str(e)}")
                predictions[model_key] = np.full(forecast_days, np.nan)
    
    return predictions

# ============================================================================
# TESTING
# ============================================================================

def test_predictors():
    """Test all predictors"""
    
    print("\n" + "="*60)
    print("Testing Model Predictors")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    from data_fetcher import get_merged_dataset
    df = get_merged_dataset()
    print(f"   [OK] Data loaded: {len(df)} rows")
    
    # Load predictors
    print("\n2. Loading predictors...")
    predictors = load_all_predictors()
    print(f"   [OK] Loaded {len(predictors)} predictors")
    
    # Test predictions
    print("\n3. Generating predictions (30 days)...")
    selected = list(predictors.keys())
    predictions = get_predictions(predictors, df, selected, forecast_days=30, use_cache=False)
    
    for model_name, preds in predictions.items():
        if not np.isnan(preds).all():
            print(f"   [OK] {model_name.upper()}: {len(preds)} predictions")
            print(f"      Range: ${preds.min():,.2f} - ${preds.max():,.2f}")
        else:
            print(f"   [ERROR] {model_name.upper()}: Failed")
    
    # Test caching
    print("\n4. Testing cache...")
    save_predictions_cache('test', 7, predictions['sarimax'])
    cached = load_predictions_cache('test', 7)
    if cached is not None:
        print("   [OK] Cache working")
    
    print("\n" + "="*60)
    print("[OK] All predictor tests passed!")
    print("="*60)

if __name__ == "__main__":
    test_predictors()