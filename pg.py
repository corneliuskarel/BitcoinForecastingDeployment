"""
Bitcoin Price Prediction - FASE 2 ONLY (3 EXPERIMENTS)
========================================================
Menjalankan FASE 2 Robustness Testing dengan 3 model terbaik:
1. SARIMAX: (1, 1, 0) (0, 0, 0, 7), Refit=1
2. ARIMAX: (1, 1, 1), Refit=1  
3. LSTM: B1, Refit=1

Total: 3 experiments (1 SARIMAX + 1 ARIMAX + 1 LSTM)

Author: Andrew Thesis
Date: January 2025
"""

import os
import warnings
import traceback
import time
import pickle
import joblib
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import gc

# Suppress warnings
warnings.simplefilter('ignore')
warnings.filterwarnings('ignore')
import logging
logging.getLogger('statsmodels').setLevel(logging.ERROR)

try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
except:
    pass

import sys
if not sys.warnoptions:
    warnings.simplefilter("ignore")

# ML Libraries
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Import config for data paths
from config import DATA_PATHS

# Set seeds
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# GPU Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Create directories
os.makedirs('models_fase2', exist_ok=True)
os.makedirs('plots/fase2', exist_ok=True)

# Error log
error_log = []

print("\n" + "="*80)
print("FASE 2 ONLY - TOP 3 BEST MODELS")
print("="*80)
print("Best Models:")
print("  1. SARIMAX: (1, 1, 0) (0, 0, 0, 7) - compound+lags - log_close")
print("  2. ARIMAX: (1, 1, 1) - compound+lags - log_close")
print("  3. LSTM: B1 - compound+lags - log_return")
print("\nOptimizations:")
print("  ✓ RobustScaler(quantile_range=(10.0, 90.0)) for exogenous")
print("  ✓ RobustScaler(quantile_range=(5.0, 95.0)) for LSTM target")
print("  ✓ maxiter=500 for ARIMAX/SARIMAX")
print("  ✓ 100% RAW DATA")
print("  ✓ AUTO-SAVE MODELS after training")
print("="*80)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

import contextlib

@contextlib.contextmanager
def suppress_warnings():
    """Context manager to suppress all warnings"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from statsmodels.tools.sm_exceptions import ConvergenceWarning
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
        except:
            pass
        yield

# ============================================================================
# METRICS
# ============================================================================

def calculate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def calculate_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

def calculate_mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def calculate_metrics(y_true, y_pred, prefix=""):
    """Calculate RMSE, MAE, MAPE"""
    mask = ~np.isnan(y_pred) & ~np.isnan(y_true)
    if mask.sum() == 0:
        return {f'{prefix}RMSE': np.nan, f'{prefix}MAE': np.nan, f'{prefix}MAPE': np.nan}
    
    return {
        f'{prefix}RMSE': calculate_rmse(y_true[mask], y_pred[mask]),
        f'{prefix}MAE': calculate_mae(y_true[mask], y_pred[mask]),
        f'{prefix}MAPE': calculate_mape(y_true[mask], y_pred[mask])
    }

# ============================================================================
# DATA LOADING & FEATURE ENGINEERING
# ============================================================================

def create_features(df):
    """Create log_close, log_return, and lag features"""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, format='mixed')
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Log features
    df['log_close'] = np.log(df['Close'])
    df['log_return'] = df['log_close'].diff()
    
    # Lag features
    df['compound_lag1'] = df['compound'].shift(1)
    df['compound_lag2'] = df['compound'].shift(2)
    df['compound_lag3'] = df['compound'].shift(3)
    
    # Drop NaN
    df = df.dropna().reset_index(drop=True)
    return df

def load_datasets():
    """Load RAW datasets"""
    print("\n" + "="*80)
    print("LOADING DATASETS")
    print("="*80)
    
    # Use paths from config.py
    df_2020_2024 = pd.read_csv(DATA_PATHS['historical_2020_2024'])
    df_2025 = pd.read_csv(DATA_PATHS['historical_2025'])
    
    df_2020_2024 = create_features(df_2020_2024)
    df_2025 = create_features(df_2025)
    
    print(f"✓ 2020-2024: {df_2020_2024.shape}")
    print(f"✓ 2025: {df_2025.shape}")
    
    return df_2020_2024, df_2025

def split_data(df, split_ratio='70_15_15'):
    """Split data into train/val/test"""
    ratios = list(map(int, split_ratio.split('_')))
    train_ratio = ratios[0] / 100
    val_ratio = ratios[1] / 100
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    
    return train, val, test

# ============================================================================
# ARIMAX/SARIMAX WALK-FORWARD
# ============================================================================

def walk_forward_sarimax(train, val, test, df_2025, target_col, exog_cols, 
                         order, seasonal_order, refit_window, scaler=None, progress_callback=None):
    """Walk-forward validation for ARIMAX/SARIMAX
    
    Args:
        progress_callback: Optional callback(progress, status) for progress updates
    """
    
    # Prepare data
    y_train = train[target_col]
    exog_train = train[exog_cols]
    y_val = val[target_col]
    exog_val = val[exog_cols]
    y_test = test[target_col]
    exog_test = test[exog_cols]
    y_2025 = df_2025[target_col]
    exog_2025 = df_2025[exog_cols]
    
    # Scale if scaler provided
    if scaler is not None:
        scaler.fit(exog_train)
        exog_train_scaled = pd.DataFrame(scaler.transform(exog_train), 
                                         index=exog_train.index, columns=exog_train.columns)
        exog_val_scaled = pd.DataFrame(scaler.transform(exog_val), 
                                       index=exog_val.index, columns=exog_val.columns)
        exog_test_scaled = pd.DataFrame(scaler.transform(exog_test), 
                                        index=exog_test.index, columns=exog_test.columns)
        exog_2025_scaled = pd.DataFrame(scaler.transform(exog_2025), 
                                        index=exog_2025.index, columns=exog_2025.columns)
    else:
        exog_train_scaled = exog_train
        exog_val_scaled = exog_val
        exog_test_scaled = exog_test
        exog_2025_scaled = exog_2025
    
    # Training predictions
    if progress_callback:
        progress_callback(0.05, "⏳ Please wait, you are in queue...")
    try:
        if seasonal_order:
            model = SARIMAX(y_train, exog=exog_train_scaled, order=order, 
                          seasonal_order=seasonal_order, enforce_stationarity=False,
                          enforce_invertibility=False)
        else:
            model = SARIMAX(y_train, exog=exog_train_scaled, order=order,
                          enforce_stationarity=False, enforce_invertibility=False)
        
        with suppress_warnings():
            fitted_model = model.fit(disp=False, maxiter=500, method='lbfgs')
        train_pred = fitted_model.fittedvalues.values
        
        # Store the initial fitted model for saving later
        final_fitted_model = fitted_model
        
        del model
        gc.collect()
        
    except Exception as e:
        raise Exception(f"Training failed: {str(e)}")
    
    # Validation predictions
    if progress_callback:
        progress_callback(0.10, "⏳ Please wait, you are in queue...")
    val_predictions = []
    history_y = y_train.tolist()
    history_exog = exog_train_scaled.values.tolist()
    
    val_pbar = tqdm(range(len(y_val)), desc="      └─ Validation", leave=False,
                    bar_format='{l_bar}{bar:20}{r_bar}', position=0, ncols=100, disable=True)
    for i in val_pbar:
        if progress_callback and i % max(1, len(y_val) // 10) == 0:
            progress = 0.10 + (i / len(y_val)) * 0.15
            progress_callback(progress, "⏳ Please wait, you are in queue...")
        if i % refit_window == 0 and i > 0:
            try:
                hist_y = pd.Series(history_y)
                hist_exog = pd.DataFrame(history_exog, columns=exog_train_scaled.columns)
                
                if seasonal_order:
                    model = SARIMAX(hist_y, exog=hist_exog, order=order,
                                  seasonal_order=seasonal_order, enforce_stationarity=False,
                                  enforce_invertibility=False)
                else:
                    model = SARIMAX(hist_y, exog=hist_exog, order=order,
                                  enforce_stationarity=False, enforce_invertibility=False)
                
                with suppress_warnings():
                    fitted_model = model.fit(disp=False, maxiter=500, method='lbfgs')
                val_pbar.set_postfix({'refit': f'{i//refit_window}'})
                
                del hist_y, hist_exog, model
                gc.collect()
                
            except:
                pass
        
        try:
            pred = fitted_model.forecast(steps=1, exog=exog_val_scaled.iloc[[i]])
            val_predictions.append(pred.values[0])
        except:
            val_predictions.append(np.nan)
        
        history_y.append(y_val.iloc[i])
        history_exog.append(exog_val_scaled.iloc[i].tolist())
    val_pbar.close()
    
    val_pred = np.array(val_predictions)
    
    # Test predictions
    if progress_callback:
        progress_callback(0.25, "⏳ Please wait, you are in queue...")
    test_predictions = []
    
    test_pbar = tqdm(range(len(y_test)), desc="      └─ Test      ", leave=False,
                     bar_format='{l_bar}{bar:20}{r_bar}', position=0, ncols=100, disable=True)
    for i in test_pbar:
        if progress_callback and i % max(1, len(y_test) // 10) == 0:
            progress = 0.25 + (i / len(y_test)) * 0.20
            progress_callback(progress, "⏳ Please wait, you are in queue...")
        if i % refit_window == 0:
            try:
                hist_y = pd.Series(history_y)
                hist_exog = pd.DataFrame(history_exog, columns=exog_train_scaled.columns)
                
                if seasonal_order:
                    model = SARIMAX(hist_y, exog=hist_exog, order=order,
                                  seasonal_order=seasonal_order, enforce_stationarity=False,
                                  enforce_invertibility=False)
                else:
                    model = SARIMAX(hist_y, exog=hist_exog, order=order,
                                  enforce_stationarity=False, enforce_invertibility=False)
                
                with suppress_warnings():
                    fitted_model = model.fit(disp=False, maxiter=500, method='lbfgs')
                test_pbar.set_postfix({'refit': f'{i//refit_window}'})
                
                # Update final model (this is the last refit)
                final_fitted_model = fitted_model
                
                del hist_y, hist_exog, model
                gc.collect()
                
            except:
                pass
        
        try:
            pred = fitted_model.forecast(steps=1, exog=exog_test_scaled.iloc[[i]])
            test_predictions.append(pred.values[0])
        except:
            test_predictions.append(np.nan)
        
        history_y.append(y_test.iloc[i])
        history_exog.append(exog_test_scaled.iloc[i].tolist())
    test_pbar.close()
    
    test_pred = np.array(test_predictions)
    
    # 2025 predictions
    if progress_callback:
        progress_callback(0.45, "⏳ Please wait, you are in queue...")
    pred_2025_list = []
    
    pred_pbar = tqdm(range(len(y_2025)), desc="      └─ Pred 2025 ", leave=False,
                     bar_format='{l_bar}{bar:20}{r_bar}', position=0, ncols=100, disable=True)
    for i in pred_pbar:
        if progress_callback and i % max(1, len(y_2025) // 10) == 0:
            progress = 0.45 + (i / len(y_2025)) * 0.50
            progress_callback(progress, "⏳ Please wait, you are in queue...")
        if i % refit_window == 0:
            try:
                hist_y = pd.Series(history_y)
                hist_exog = pd.DataFrame(history_exog, columns=exog_train_scaled.columns)
                
                if seasonal_order:
                    model = SARIMAX(hist_y, exog=hist_exog, order=order,
                                  seasonal_order=seasonal_order, enforce_stationarity=False,
                                  enforce_invertibility=False)
                else:
                    model = SARIMAX(hist_y, exog=hist_exog, order=order,
                                  enforce_stationarity=False, enforce_invertibility=False)
                
                with suppress_warnings():
                    fitted_model = model.fit(disp=False, maxiter=500, method='lbfgs')
                pred_pbar.set_postfix({'refit': f'{i//refit_window}'})
                
                # Update final model (this is the last refit)
                final_fitted_model = fitted_model
                
                del hist_y, hist_exog, model
                gc.collect()
                
            except:
                pass
        
        try:
            pred = fitted_model.forecast(steps=1, exog=exog_2025_scaled.iloc[[i]])
            pred_2025_list.append(pred.values[0])
        except:
            pred_2025_list.append(np.nan)
        
        history_y.append(y_2025.iloc[i])
        history_exog.append(exog_2025_scaled.iloc[i].tolist())
    pred_pbar.close()
    
    pred_2025 = np.array(pred_2025_list)
    
    # Convert to price if target is log_close
    if target_col == 'log_close':
        train_pred = np.exp(train_pred)
        train_actual = train['Close'].values
        val_pred = np.exp(val_pred)
        val_actual = val['Close'].values
        test_pred = np.exp(test_pred)
        test_actual = test['Close'].values
        pred_2025 = np.exp(pred_2025)
        actual_2025 = df_2025['Close'].values
    elif target_col.lower() == 'close':
        train_actual = train['Close'].values
        val_actual = val['Close'].values
        test_actual = test['Close'].values
        actual_2025 = df_2025['Close'].values
    else:
        train_actual = y_train.values
        val_actual = y_val.values
        test_actual = y_test.values
        actual_2025 = y_2025.values
    
    del history_y, history_exog
    gc.collect()
    
    return {
        'train_dates': train['Date'].values,
        'train_actual': train_actual,
        'train_pred': train_pred,
        'val_dates': val['Date'].values,
        'val_actual': val_actual,
        'val_pred': val_pred,
        'test_dates': test['Date'].values,
        'test_actual': test_actual,
        'test_pred': test_pred,
        'dates_2025': df_2025['Date'].values,
        'actual_2025': actual_2025,
        'pred_2025': pred_2025,
        'fitted_model': final_fitted_model,
        'scaler': scaler
    }

# ============================================================================
# LSTM MODEL
# ============================================================================

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, sequence_length, already_sequenced=False):
        self.X = X
        self.y = y
        self.sequence_length = sequence_length
        self.already_sequenced = already_sequenced
        
    def __len__(self):
        if self.already_sequenced:
            return len(self.X)
        return len(self.X) - self.sequence_length
    
    def __getitem__(self, idx):
        if self.already_sequenced:
            return torch.FloatTensor(self.X[idx]), torch.FloatTensor([self.y[idx]])
        else:
            X_seq = self.X[idx:idx+self.sequence_length]
            y_target = self.y[idx+self.sequence_length]
            return torch.FloatTensor(X_seq), torch.FloatTensor([y_target])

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

def create_sequences(X, y, sequence_length):
    X_seq, y_seq = [], []
    for i in range(sequence_length, len(X)):
        X_seq.append(X[i-sequence_length:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)

def train_lstm(model, train_loader, val_loader, epochs=50, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    criterion = nn.HuberLoss()
    
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
        
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_losses.append(loss.item())
        
        val_loss = np.mean(val_losses)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    return model

def walk_forward_lstm(train, val, test, df_2025, target_col, feature_cols, 
                     refit_window, sequence_length=21, device='cpu', progress_callback=None):
    """Walk-forward validation for LSTM
    
    Args:
        progress_callback: Optional callback(progress, status) for progress updates
    """
    
    # Prepare arrays
    X_train = train[feature_cols].values
    y_train = train[target_col].values.reshape(-1, 1)
    X_val = val[feature_cols].values
    y_val = val[target_col].values.reshape(-1, 1)
    X_test = test[feature_cols].values
    y_test = test[target_col].values.reshape(-1, 1)
    X_2025 = df_2025[feature_cols].values
    y_2025 = df_2025[target_col].values.reshape(-1, 1)
    
    # Scale
    scaler_X = RobustScaler(quantile_range=(10.0, 90.0))
    scaler_y = RobustScaler(quantile_range=(5.0, 95.0))
    scaler_X.fit(X_train)
    scaler_y.fit(y_train)
    
    X_train_scaled = scaler_X.transform(X_train)
    y_train_scaled = scaler_y.transform(y_train).flatten()
    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val).flatten()
    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test).flatten()
    X_2025_scaled = scaler_X.transform(X_2025)
    y_2025_scaled = scaler_y.transform(y_2025).flatten()
    
    # Training predictions
    if progress_callback:
        progress_callback(0.05, "⏳ Please wait, you are in queue...")
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, sequence_length)
    val_split = int(len(X_train_seq) * 0.9)
    X_tr, X_vl = X_train_seq[:val_split], X_train_seq[val_split:]
    y_tr, y_vl = y_train_seq[:val_split], y_train_seq[val_split:]
    
    train_dataset = TimeSeriesDataset(X_tr, y_tr, sequence_length, already_sequenced=True)
    val_dataset = TimeSeriesDataset(X_vl, y_vl, sequence_length, already_sequenced=True)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    input_size = X_train_seq.shape[2]
    model = LSTMModel(input_size=input_size)
    if progress_callback:
        progress_callback(0.10, "⏳ Please wait, you are in queue...")
    model = train_lstm(model, train_loader, val_loader, epochs=50, device=device)
    
    model.eval()
    with torch.no_grad():
        X_train_tensor = torch.FloatTensor(X_train_seq).to(device)
        train_pred_scaled = model(X_train_tensor).cpu().numpy().flatten()
    
    train_pred = scaler_y.inverse_transform(train_pred_scaled.reshape(-1, 1)).flatten()
    train_actual = y_train[sequence_length:].flatten()
    train_dates = train['Date'].iloc[sequence_length:].values
    
    # Validation predictions
    if progress_callback:
        progress_callback(0.25, "⏳ Please wait, you are in queue...")
    val_predictions = []
    history_X = list(X_train_scaled)
    history_y = list(y_train_scaled)
    
    val_pbar = tqdm(range(len(X_val_scaled)), desc="      └─ Validation", leave=False,
                    bar_format='{l_bar}{bar:20}{r_bar}', position=0, ncols=100, disable=True)
    for t in val_pbar:
        if progress_callback and t % max(1, len(X_val_scaled) // 10) == 0:
            progress = 0.25 + (t / len(X_val_scaled)) * 0.20
            progress_callback(progress, "⏳ Please wait, you are in queue...")
        if t % refit_window == 0 and t > 0:
            X_hist = np.array(history_X[-252:])
            y_hist = np.array(history_y[-252:])
            
            if len(X_hist) >= sequence_length + 10:
                X_seq, y_seq = create_sequences(X_hist, y_hist, sequence_length)
                val_split = int(len(X_seq) * 0.9)
                X_tr, X_vl = X_seq[:val_split], X_seq[val_split:]
                y_tr, y_vl = y_seq[:val_split], y_seq[val_split:]
                
                train_dataset = TimeSeriesDataset(X_tr, y_tr, sequence_length, already_sequenced=True)
                val_dataset = TimeSeriesDataset(X_vl, y_vl, sequence_length, already_sequenced=True)
                train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
                
                model = LSTMModel(input_size=input_size)
                model = train_lstm(model, train_loader, val_loader, epochs=50, device=device)
                val_pbar.set_postfix({'refit': f'{t//refit_window}'})
                
                del X_hist, y_hist, X_seq, y_seq, X_tr, X_vl, y_tr, y_vl
                del train_dataset, val_dataset, train_loader, val_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        if len(history_X) >= sequence_length:
            X_seq = np.array(history_X[-sequence_length:]).reshape(1, sequence_length, -1)
            X_tensor = torch.FloatTensor(X_seq).to(device)
            
            model.eval()
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().numpy()[0, 0]
            
            pred = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
            val_predictions.append(pred)
        else:
            val_predictions.append(np.nan)
        
        history_X.append(X_val_scaled[t])
        history_y.append(y_val_scaled[t])
    val_pbar.close()
    
    val_pred = np.array(val_predictions)
    val_actual = y_val.flatten()
    val_dates = val['Date'].values
    
    # Test predictions
    if progress_callback:
        progress_callback(0.45, "⏳ Please wait, you are in queue...")
    test_predictions = []
    
    test_pbar = tqdm(range(len(X_test_scaled)), desc="      └─ Test      ", leave=False,
                     bar_format='{l_bar}{bar:20}{r_bar}', position=0, ncols=100, disable=True)
    for t in test_pbar:
        if progress_callback and t % max(1, len(X_test_scaled) // 10) == 0:
            progress = 0.45 + (t / len(X_test_scaled)) * 0.20
            progress_callback(progress, "⏳ Please wait, you are in queue...")
        if t % refit_window == 0:
            X_hist = np.array(history_X[-252:])
            y_hist = np.array(history_y[-252:])
            
            if len(X_hist) >= sequence_length + 10:
                X_seq, y_seq = create_sequences(X_hist, y_hist, sequence_length)
                val_split = int(len(X_seq) * 0.9)
                X_tr, X_vl = X_seq[:val_split], X_seq[val_split:]
                y_tr, y_vl = y_seq[:val_split], y_seq[val_split:]
                
                train_dataset = TimeSeriesDataset(X_tr, y_tr, sequence_length, already_sequenced=True)
                val_dataset = TimeSeriesDataset(X_vl, y_vl, sequence_length, already_sequenced=True)
                train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
                
                model = LSTMModel(input_size=input_size)
                model = train_lstm(model, train_loader, val_loader, epochs=50, device=device)
                test_pbar.set_postfix({'refit': f'{t//refit_window}'})
                
                del X_hist, y_hist, X_seq, y_seq, X_tr, X_vl, y_tr, y_vl
                del train_dataset, val_dataset, train_loader, val_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        if len(history_X) >= sequence_length:
            X_seq = np.array(history_X[-sequence_length:]).reshape(1, sequence_length, -1)
            X_tensor = torch.FloatTensor(X_seq).to(device)
            
            model.eval()
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().numpy()[0, 0]
            
            pred = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
            test_predictions.append(pred)
        else:
            test_predictions.append(np.nan)
        
        history_X.append(X_test_scaled[t])
        history_y.append(y_test_scaled[t])
    test_pbar.close()
    
    test_pred = np.array(test_predictions)
    test_actual = y_test.flatten()
    test_dates = test['Date'].values
    
    # 2025 predictions
    if progress_callback:
        progress_callback(0.65, "⏳ Please wait, you are in queue...")
    pred_2025_list = []
    
    pred_pbar = tqdm(range(len(X_2025_scaled)), desc="      └─ Pred 2025 ", leave=False,
                     bar_format='{l_bar}{bar:20}{r_bar}', position=0, ncols=100, disable=True)
    for t in pred_pbar:
        if progress_callback and t % max(1, len(X_2025_scaled) // 10) == 0:
            progress = 0.65 + (t / len(X_2025_scaled)) * 0.30
            progress_callback(progress, "⏳ Please wait, you are in queue...")
        if t % refit_window == 0:
            X_hist = np.array(history_X[-252:])
            y_hist = np.array(history_y[-252:])
            
            if len(X_hist) >= sequence_length + 10:
                X_seq, y_seq = create_sequences(X_hist, y_hist, sequence_length)
                val_split = int(len(X_seq) * 0.9)
                X_tr, X_vl = X_seq[:val_split], X_seq[val_split:]
                y_tr, y_vl = y_seq[:val_split], y_seq[val_split:]
                
                train_dataset = TimeSeriesDataset(X_tr, y_tr, sequence_length, already_sequenced=True)
                val_dataset = TimeSeriesDataset(X_vl, y_vl, sequence_length, already_sequenced=True)
                train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
                
                model = LSTMModel(input_size=input_size)
                model = train_lstm(model, train_loader, val_loader, epochs=50, device=device)
                pred_pbar.set_postfix({'refit': f'{t//refit_window}'})
                
                del X_hist, y_hist, X_seq, y_seq, X_tr, X_vl, y_tr, y_vl
                del train_dataset, val_dataset, train_loader, val_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        if len(history_X) >= sequence_length:
            X_seq = np.array(history_X[-sequence_length:]).reshape(1, sequence_length, -1)
            X_tensor = torch.FloatTensor(X_seq).to(device)
            
            model.eval()
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().numpy()[0, 0]
            
            pred = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
            pred_2025_list.append(pred)
        else:
            pred_2025_list.append(np.nan)
        
        history_X.append(X_2025_scaled[t])
        history_y.append(y_2025_scaled[t])
    pred_pbar.close()
    
    pred_2025 = np.array(pred_2025_list)
    actual_2025 = y_2025.flatten()
    dates_2025 = df_2025['Date'].values
    
    # Reconstruct prices if target is log_return
    if target_col == 'log_return':
        # Training
        train_prices = []
        for i, log_ret in enumerate(train_pred):
            if i == 0:
                last_price = train['Close'].iloc[sequence_length - 1]
            else:
                last_price = train['Close'].iloc[sequence_length + i - 1]
            pred_price = last_price * np.exp(log_ret)
            train_prices.append(pred_price)
        train_pred = np.array(train_prices)
        train_actual = train['Close'].iloc[sequence_length:].values
        
        # Validation
        val_prices = []
        for i, log_ret in enumerate(val_pred):
            if np.isnan(log_ret):
                val_prices.append(np.nan)
            else:
                if i == 0:
                    last_price = train['Close'].iloc[-1]
                else:
                    last_price = val['Close'].iloc[i - 1]
                pred_price = last_price * np.exp(log_ret)
                val_prices.append(pred_price)
        val_pred = np.array(val_prices)
        val_actual = val['Close'].values
        
        # Test
        test_prices = []
        for i, log_ret in enumerate(test_pred):
            if np.isnan(log_ret):
                test_prices.append(np.nan)
            else:
                if i == 0:
                    last_price = val['Close'].iloc[-1]
                else:
                    last_price = test['Close'].iloc[i - 1]
                pred_price = last_price * np.exp(log_ret)
                test_prices.append(pred_price)
        test_pred = np.array(test_prices)
        test_actual = test['Close'].values
        
        # 2025
        prices_2025 = []
        for i, log_ret in enumerate(pred_2025):
            if np.isnan(log_ret):
                prices_2025.append(np.nan)
            else:
                if i == 0:
                    last_price = test['Close'].iloc[-1]
                else:
                    last_price = df_2025['Close'].iloc[i - 1]
                pred_price = last_price * np.exp(log_ret)
                prices_2025.append(pred_price)
        pred_2025 = np.array(prices_2025)
        actual_2025 = df_2025['Close'].values
    elif target_col.lower() == 'close':
        train_actual = train['Close'].iloc[sequence_length:].values
        val_actual = val['Close'].values
        test_actual = test['Close'].values
        actual_2025 = df_2025['Close'].values
    
    return {
        'train_dates': train_dates,
        'train_actual': train_actual,
        'train_pred': train_pred,
        'val_dates': val_dates,
        'val_actual': val_actual,
        'val_pred': val_pred,
        'test_dates': test_dates,
        'test_actual': test_actual,
        'test_pred': test_pred,
        'dates_2025': dates_2025,
        'actual_2025': actual_2025,
        'pred_2025': pred_2025,
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y
    }

# ============================================================================
# PLOTTING
# ============================================================================

def plot_predictions(result, title, filename):
    """Create 4-panel prediction plot"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    # Training
    ax1 = axes[0, 0]
    ax1.plot(result['train_dates'], result['train_actual'], label='Actual', color='blue', alpha=0.7)
    ax1.plot(result['train_dates'], result['train_pred'], label='Predicted', color='red', alpha=0.7)
    ax1.set_title('Training Set')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price (USD)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Validation
    ax2 = axes[0, 1]
    mask = ~np.isnan(result['val_pred'])
    ax2.plot(result['val_dates'][mask], result['val_actual'][mask], label='Actual', color='blue', alpha=0.7)
    ax2.plot(result['val_dates'][mask], result['val_pred'][mask], label='Predicted', color='red', alpha=0.7)
    ax2.set_title('Validation Set')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Price (USD)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # Test
    ax3 = axes[1, 0]
    mask = ~np.isnan(result['test_pred'])
    ax3.plot(result['test_dates'][mask], result['test_actual'][mask], label='Actual', color='blue', alpha=0.7)
    ax3.plot(result['test_dates'][mask], result['test_pred'][mask], label='Predicted', color='red', alpha=0.7)
    ax3.set_title('Test Set')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Price (USD)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 2025
    ax4 = axes[1, 1]
    mask = ~np.isnan(result['pred_2025'])
    ax4.plot(result['dates_2025'][mask], result['actual_2025'][mask], label='Actual', color='blue', alpha=0.7)
    ax4.plot(result['dates_2025'][mask], result['pred_2025'][mask], label='Predicted', color='red', alpha=0.7)
    ax4.set_title('2025 Predictions')
    ax4.set_xlabel('Date')
    ax4.set_ylabel('Price (USD)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

# ============================================================================
# MODEL SAVING FUNCTIONS
# ============================================================================

def save_arimax_sarimax_model(fitted_model, scaler, model_name, config, metrics):
    """Save ARIMAX/SARIMAX model with all components"""
    
    model_data = {
        'model': fitted_model,
        'scaler': scaler,
        'config': config,
        'metrics': metrics,
        'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Save as .joblib
    joblib_path = f'models_fase2/{model_name}_model.joblib'
    joblib.dump(model_data, joblib_path)
    
    # Save as .pkl
    pkl_path = f'models_fase2/{model_name}_model.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save scaler separately
    scaler_joblib = f'models_fase2/{model_name}_scaler.joblib'
    joblib.dump(scaler, scaler_joblib)
    
    scaler_pkl = f'models_fase2/{model_name}_scaler.pkl'
    with open(scaler_pkl, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"    ✓ Model saved: {model_name}")

def save_lstm_model(model, scaler_X, scaler_y, model_name, config, metrics):
    """Save LSTM model with all components"""
    
    # Save model state
    model_state = {
        'model_state_dict': model.state_dict(),
        'config': config,
        'metrics': metrics,
        'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Save as .pt
    pt_path = f'models_fase2/{model_name}_model.pt'
    torch.save(model_state, pt_path)
    
    # Save as .pth
    pth_path = f'models_fase2/{model_name}_model.pth'
    torch.save(model_state, pth_path)
    
    # Save scalers
    joblib.dump(scaler_X, f'models_fase2/{model_name}_scaler_X.joblib')
    joblib.dump(scaler_y, f'models_fase2/{model_name}_scaler_y.joblib')
    
    with open(f'models_fase2/{model_name}_scaler_X.pkl', 'wb') as f:
        pickle.dump(scaler_X, f)
    
    with open(f'models_fase2/{model_name}_scaler_y.pkl', 'wb') as f:
        pickle.dump(scaler_y, f)
    
    print(f"    ✓ Model saved: {model_name}")

# ============================================================================
# MODEL LOADING FUNCTIONS
# ============================================================================

def load_arimax_sarimax_model(model_name):
    """Load ARIMAX/SARIMAX model from file"""
    try:
        # Try loading from joblib first
        model_path = f'models_fase2/{model_name}_model.joblib'
        if os.path.exists(model_path):
            model_data = joblib.load(model_path)
            print(f"✓ Model loaded: {model_name}")
            return model_data
        
        # Try pkl
        model_path = f'models_fase2/{model_name}_model.pkl'
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            print(f"✓ Model loaded: {model_name}")
            return model_data
        
        print(f"✗ Model not found: {model_name}")
        return None
    except Exception as e:
        print(f"✗ Error loading model {model_name}: {str(e)}")
        return None

def load_lstm_model(model_name, input_size):
    """Load LSTM model from file"""
    try:
        # Load model state
        model_path = f'models_fase2/{model_name}_model.pt'
        if not os.path.exists(model_path):
            model_path = f'models_fase2/{model_name}_model.pth'
        
        if os.path.exists(model_path):
            model_state = torch.load(model_path, map_location=device)
            
            # Recreate model
            model = LSTMModel(input_size=input_size)
            model.load_state_dict(model_state['model_state_dict'])
            model.eval()
            
            # Load scalers
            scaler_X = joblib.load(f'models_fase2/{model_name}_scaler_X.joblib')
            scaler_y = joblib.load(f'models_fase2/{model_name}_scaler_y.joblib')
            
            print(f"✓ Model loaded: {model_name}")
            return {
                'model': model,
                'scaler_X': scaler_X,
                'scaler_y': scaler_y,
                'config': model_state['config'],
                'metrics': model_state['metrics']
            }
        
        print(f"✗ Model not found: {model_name}")
        return None
    except Exception as e:
        print(f"✗ Error loading model {model_name}: {str(e)}")
        return None
    
# ============================================================================
# FASE 2: ROBUSTNESS TESTING (3 EXPERIMENTS - FIXED VERSION)
# ============================================================================

def run_fase2():
    """
    Run FASE 2 with TOP 3 BEST models only
    Total: 3 experiments
    1. SARIMAX (1,1,0)(0,0,0,7) - compound+lags - log_close
    2. ARIMAX (1,1,1) - compound+lags - log_close
    3. LSTM B1 - compound+lags - log_return
    """
    print("\n" + "="*80)
    print("FASE 2: TOP 3 BEST MODELS ONLY")
    print("="*80)
    
    start_time_fase2 = time.time()
    
    # Load datasets
    df_raw_2020_2024, df_raw_2025 = load_datasets()
    
    # Split data
    train, val, test = split_data(df_raw_2020_2024)
    
    print(f"\nData split:")
    print(f"  Train: {len(train)} rows")
    print(f"  Val: {len(val)} rows")
    print(f"  Test: {len(test)} rows")
    print(f"  2025: {len(df_raw_2025)} rows")
    
    # Best model configurations
    best_arimax_order = (1, 1, 1)
    best_arimax_refit = 1
    
    best_sarimax_order = (1, 1, 0)
    best_sarimax_seasonal = (0, 0, 0, 7)
    best_sarimax_refit = 1
    
    best_lstm_refit = 1
    
    # Fixed configuration: compound+lags only
    exog_cols = ['compound', 'compound_lag1', 'compound_lag2', 'compound_lag3']
    exog_name = 'compound+lags'
    
    results_fase2 = []
    experiment_num = 1
    
    # ========================================================================
    # EXPERIMENT 1: SARIMAX - compound+lags - log_close
    # ========================================================================
    print("\n" + "-"*80)
    print("[1/3] SARIMAX (1,1,0)(0,0,0,7) - compound+lags - log_close")
    print("-"*80)
    
    target = 'log_close'
    start_time = time.time()
    
    try:
        result = walk_forward_sarimax(
            train, val, test, df_raw_2025,
            target_col=target,
            exog_cols=exog_cols,
            order=best_sarimax_order,
            seasonal_order=best_sarimax_seasonal,
            refit_window=best_sarimax_refit,
            scaler=RobustScaler(quantile_range=(10.0, 90.0))
        )
        
        runtime = time.time() - start_time
        
        # Calculate metrics
        train_metrics = calculate_metrics(result['train_actual'], result['train_pred'], 'Train_')
        val_metrics = calculate_metrics(result['val_actual'], result['val_pred'], 'Val_')
        test_metrics = calculate_metrics(result['test_actual'], result['test_pred'], 'Test_')
        pred_metrics = calculate_metrics(result['actual_2025'], result['pred_2025'], 'Pred2025_')
        
        # Store results
        results_fase2.append({
            'Experiment': experiment_num,
            'Model': 'SARIMAX',
            'Order': str(best_sarimax_order),
            'Seasonal': str(best_sarimax_seasonal),
            'Refit_Window': best_sarimax_refit,
            'Dataset': 'raw',
            'Exog': exog_name,
            'Target': target,
            'Runtime_seconds': runtime,
            **train_metrics, **val_metrics, **test_metrics, **pred_metrics
        })
        
        # Plot
        plot_predictions(result,
                       f"SARIMAX (1,1,0)(0,0,0,7) - {exog_name} - {target}",
                       f"plots/fase2/sarimax_best_{exog_name}_{target}.png")
        
        print(f"✓ Success - Test RMSE: {test_metrics['Test_RMSE']:.2f}, Runtime: {runtime:.2f}s")
        
        # Save model
        model_name = f"sarimax_best_{exog_name}_{target}"
        config = {
            'order': str(best_sarimax_order),
            'seasonal_order': str(best_sarimax_seasonal),
            'refit_window': best_sarimax_refit,
            'target': target,
            'exog': exog_name,
            'exog_cols': exog_cols,
            'dataset': 'raw'
        }
        save_arimax_sarimax_model(
            result['fitted_model'], 
            result['scaler'], 
            model_name, 
            config, 
            {**test_metrics, **pred_metrics}
        )
        
    except Exception as e:
        runtime = time.time() - start_time
        error_msg = f"Exp {experiment_num}: SARIMAX - {str(e)}"
        error_log.append(error_msg)
        print(f"✗ Error: {str(e)[:100]}")
        
        results_fase2.append({
            'Experiment': experiment_num,
            'Model': 'SARIMAX',
            'Order': str(best_sarimax_order),
            'Seasonal': str(best_sarimax_seasonal),
            'Refit_Window': best_sarimax_refit,
            'Dataset': 'raw',
            'Exog': exog_name,
            'Target': target,
            'Runtime_seconds': runtime,
            'Train_RMSE': np.nan, 'Train_MAE': np.nan, 'Train_MAPE': np.nan,
            'Val_RMSE': np.nan, 'Val_MAE': np.nan, 'Val_MAPE': np.nan,
            'Test_RMSE': np.nan, 'Test_MAE': np.nan, 'Test_MAPE': np.nan,
            'Pred2025_RMSE': np.nan, 'Pred2025_MAE': np.nan, 'Pred2025_MAPE': np.nan
        })
    
    experiment_num += 1
    gc.collect()
    
    # ========================================================================
    # EXPERIMENT 2: ARIMAX - compound+lags - log_close
    # ========================================================================
    print("\n" + "-"*80)
    print("[2/3] ARIMAX (1,1,1) - compound+lags - log_close")
    print("-"*80)
    
    target = 'log_close'
    start_time = time.time()
    
    try:
        result = walk_forward_sarimax(
            train, val, test, df_raw_2025,
            target_col=target,
            exog_cols=exog_cols,
            order=best_arimax_order,
            seasonal_order=None,
            refit_window=best_arimax_refit,
            scaler=RobustScaler(quantile_range=(10.0, 90.0))
        )
        
        runtime = time.time() - start_time
        
        # Calculate metrics
        train_metrics = calculate_metrics(result['train_actual'], result['train_pred'], 'Train_')
        val_metrics = calculate_metrics(result['val_actual'], result['val_pred'], 'Val_')
        test_metrics = calculate_metrics(result['test_actual'], result['test_pred'], 'Test_')
        pred_metrics = calculate_metrics(result['actual_2025'], result['pred_2025'], 'Pred2025_')
        
        # Store results
        results_fase2.append({
            'Experiment': experiment_num,
            'Model': 'ARIMAX',
            'Order': str(best_arimax_order),
            'Refit_Window': best_arimax_refit,
            'Dataset': 'raw',
            'Exog': exog_name,
            'Target': target,
            'Runtime_seconds': runtime,
            **train_metrics, **val_metrics, **test_metrics, **pred_metrics
        })
        
        # Plot
        plot_predictions(result,
                       f"ARIMAX (1,1,1) - {exog_name} - {target}",
                       f"plots/fase2/arimax_best_{exog_name}_{target}.png")
        
        print(f"✓ Success - Test RMSE: {test_metrics['Test_RMSE']:.2f}, Runtime: {runtime:.2f}s")
        
        # Save model
        model_name = f"arimax_best_{exog_name}_{target}"
        config = {
            'order': str(best_arimax_order),
            'seasonal_order': 'None',
            'refit_window': best_arimax_refit,
            'target': target,
            'exog': exog_name,
            'exog_cols': exog_cols,
            'dataset': 'raw'
        }
        save_arimax_sarimax_model(
            result['fitted_model'], 
            result['scaler'], 
            model_name, 
            config, 
            {**test_metrics, **pred_metrics}
        )
        
    except Exception as e:
        runtime = time.time() - start_time
        error_msg = f"Exp {experiment_num}: ARIMAX - {str(e)}"
        error_log.append(error_msg)
        print(f"✗ Error: {str(e)[:100]}")
        
        results_fase2.append({
            'Experiment': experiment_num,
            'Model': 'ARIMAX',
            'Order': str(best_arimax_order),
            'Refit_Window': best_arimax_refit,
            'Dataset': 'raw',
            'Exog': exog_name,
            'Target': target,
            'Runtime_seconds': runtime,
            'Train_RMSE': np.nan, 'Train_MAE': np.nan, 'Train_MAPE': np.nan,
            'Val_RMSE': np.nan, 'Val_MAE': np.nan, 'Val_MAPE': np.nan,
            'Test_RMSE': np.nan, 'Test_MAE': np.nan, 'Test_MAPE': np.nan,
            'Pred2025_RMSE': np.nan, 'Pred2025_MAE': np.nan, 'Pred2025_MAPE': np.nan
        })
    
    experiment_num += 1
    gc.collect()
    
    # ========================================================================
    # EXPERIMENT 3: LSTM - compound+lags - log_return
    # ========================================================================
    print("\n" + "-"*80)
    print("[3/3] LSTM B1 - compound+lags - log_return")
    print("-"*80)
    
    target = 'log_return'
    lstm_features = ['log_close'] + exog_cols
    start_time = time.time()
    
    try:
        result = walk_forward_lstm(
            train, val, test, df_raw_2025,
            target_col=target,
            feature_cols=lstm_features,
            refit_window=best_lstm_refit,
            sequence_length=21,
            device=device
        )
        
        runtime = time.time() - start_time
        
        # Calculate metrics
        train_metrics = calculate_metrics(result['train_actual'], result['train_pred'], 'Train_')
        val_metrics = calculate_metrics(result['val_actual'], result['val_pred'], 'Val_')
        test_metrics = calculate_metrics(result['test_actual'], result['test_pred'], 'Test_')
        pred_metrics = calculate_metrics(result['actual_2025'], result['pred_2025'], 'Pred2025_')
        
        # Store results
        results_fase2.append({
            'Experiment': experiment_num,
            'Model': 'LSTM',
            'Order': 'B1',
            'Refit_Window': best_lstm_refit,
            'Dataset': 'raw',
            'Exog': exog_name,
            'Target': target,
            'Runtime_seconds': runtime,
            **train_metrics, **val_metrics, **test_metrics, **pred_metrics
        })
        
        # Plot
        plot_predictions(result,
                       f"LSTM B1 - {exog_name} - {target}",
                       f"plots/fase2/lstm_best_{exog_name}_{target}.png")
        
        print(f"✓ Success - Test RMSE: {test_metrics['Test_RMSE']:.2f}, Runtime: {runtime:.2f}s")
        
        # Save model
        model_name = f"lstm_best_{exog_name}_{target}"
        config = {
            'order': 'B1',
            'refit_window': best_lstm_refit,
            'target': target,
            'exog': exog_name,
            'feature_cols': lstm_features,
            'sequence_length': 21,
            'dataset': 'raw',
            'input_size': result['model'].lstm1.input_size
        }
        save_lstm_model(
            result['model'], 
            result['scaler_X'], 
            result['scaler_y'], 
            model_name, 
            config, 
            {**test_metrics, **pred_metrics}
        )
        
    except Exception as e:
        runtime = time.time() - start_time
        error_msg = f"Exp {experiment_num}: LSTM - {str(e)}"
        error_log.append(error_msg)
        print(f"✗ Error: {str(e)[:100]}")
        
        results_fase2.append({
            'Experiment': experiment_num,
            'Model': 'LSTM',
            'Order': 'B1',
            'Refit_Window': best_lstm_refit,
            'Dataset': 'raw',
            'Exog': exog_name,
            'Target': target,
            'Runtime_seconds': runtime,
            'Train_RMSE': np.nan, 'Train_MAE': np.nan, 'Train_MAPE': np.nan,
            'Val_RMSE': np.nan, 'Val_MAE': np.nan, 'Val_MAPE': np.nan,
            'Test_RMSE': np.nan, 'Test_MAE': np.nan, 'Test_MAPE': np.nan,
            'Pred2025_RMSE': np.nan, 'Pred2025_MAE': np.nan, 'Pred2025_MAPE': np.nan
        })
    
    experiment_num += 1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    
    # Save results
    df_results_fase2 = pd.DataFrame(results_fase2)
    df_results_fase2.to_csv('fase2_top3_results.csv', index=False)
    
    fase2_time = time.time() - start_time_fase2
    print("\n" + "="*80)
    print(f"FASE 2 COMPLETED in {fase2_time/60:.2f} minutes")
    print(f"Results saved to: fase2_top3_results.csv")
    print("="*80)
    
    # Display summary
    print("\n" + "="*80)
    print("TOP 3 MODELS RESULTS SUMMARY")
    print("="*80)
    
    df_valid = df_results_fase2[~df_results_fase2['Test_RMSE'].isna()]
    
    if len(df_valid) > 0:
        print("\nAll Models Performance:")
        summary = df_valid[['Experiment', 'Model', 'Order', 'Target', 'Test_RMSE', 'Test_MAE', 'Test_MAPE', 'Pred2025_RMSE', 'Pred2025_MAE']]
        print(summary.to_string(index=False))
        
        print("\n\nBest Model by Test RMSE:")
        best_model = df_valid.nsmallest(1, 'Test_RMSE').iloc[0]
        print(f"  Model: {best_model['Model']}")
        print(f"  Order: {best_model['Order']}")
        print(f"  Target: {best_model['Target']}")
        print(f"  Test RMSE: {best_model['Test_RMSE']:.2f}")
        print(f"  Test MAE: {best_model['Test_MAE']:.2f}")
        print(f"  Test MAPE: {best_model['Test_MAPE']:.2f}%")
        print(f"  Pred2025 RMSE: {best_model['Pred2025_RMSE']:.2f}")
    
    return df_results_fase2

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("BITCOIN PRICE PREDICTION - TOP 3 BEST MODELS")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nTotal Experiments: 3")
    print("  1. SARIMAX: (1, 1, 0) (0, 0, 0, 7) - compound+lags - log_close")
    print("  2. ARIMAX: (1, 1, 1) - compound+lags - log_close")
    print("  3. LSTM: B1 - compound+lags - log_return")
    
    total_start_time = time.time()
    
    try:
        # Run FASE 2
        df_results = run_fase2()
        
        # Save error log if any
        if error_log:
            with open('error_log_fase2.txt', 'w') as f:
                f.write('\n'.join(error_log))
            print(f"\n✓ Error log saved: {len(error_log)} errors recorded")
        
        total_time = time.time() - total_start_time
        
        print("\n" + "="*80)
        print("ALL EXPERIMENTS COMPLETED")
        print("="*80)
        print(f"Total Runtime: {total_time/60:.2f} minutes")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\nGenerated Files:")
        print("  - fase2_top3_results.csv (3 experiments)")
        print("  - plots/fase2/*.png (3 plots)")
        print("  - models_fase2/ (3 saved models)")
        print("    ├── sarimax_best_compound+lags_log_close.*")
        print("    ├── arimax_best_compound+lags_log_close.*")
        print("    └── lstm_best_compound+lags_log_return.*")
        if error_log:
            print("  - error_log_fase2.txt")
        
        print("\n" + "="*80)
        print("MODELS SAVED:")
        print("="*80)
        print("Each model saved with:")
        print("  ARIMAX/SARIMAX:")
        print("    - {model_name}_model.joblib / .pkl")
        print("    - {model_name}_scaler.joblib / .pkl")
        print("  LSTM:")
        print("    - {model_name}_model.pt / .pth")
        print("    - {model_name}_scaler_X.joblib / .pkl")
        print("    - {model_name}_scaler_y.joblib / .pkl")
        
        print("\n" + "="*80)
        print("OPTIMIZATIONS APPLIED:")
        print("="*80)
        print("✅ RobustScaler(quantile_range=(10.0, 90.0)) for exogenous")
        print("✅ RobustScaler(quantile_range=(5.0, 95.0)) for LSTM target")
        print("✅ maxiter=500 for all ARIMAX/SARIMAX")
        print("✅ Aggressive memory cleanup after each refit")
        print("✅ 100% RAW DATA")
        print("✅ AUTO-SAVE MODELS after training")
        print("="*80)
        
    except Exception as e:
        print(f"\n✗ CRITICAL ERROR: {str(e)}")
        print(traceback.format_exc())
        
        # Save error log
        error_log.append(f"CRITICAL ERROR: {str(e)}\n{traceback.format_exc()}")
        with open('error_log_fase2.txt', 'w') as f:
            f.write('\n'.join(error_log))

if __name__ == "__main__":
    main()