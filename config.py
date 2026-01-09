"""
Bitcoin AI Trading Dashboard - Configuration
=============================================
All configuration constants in one place

Author: Andrew Thesis
Date: January 2025
"""

import os
from pathlib import Path

# ============================================================================
# PATHS
# ============================================================================

# Base directory
BASE_DIR = Path(__file__).parent

# Model paths
MODELS_DIR = BASE_DIR / "models_fase2"
MODEL_PATHS = {
    'sarimax': {
        'model': MODELS_DIR / "sarimax_best_compound+lags_log_close_model.joblib",
        'scaler': MODELS_DIR / "sarimax_best_compound+lags_log_close_scaler.joblib",
        'display_name': 'SARIMAX (1,1,0)(0,0,0,7)',
        'order': '(1,1,0)',
        'seasonal': '(0,0,0,7)',
        'target': 'log_close',
        'color': '#a855f7'  # Purple
    },
    'arimax': {
        'model': MODELS_DIR / "arimax_best_compound+lags_log_close_model.joblib",
        'scaler': MODELS_DIR / "arimax_best_compound+lags_log_close_scaler.joblib",
        'display_name': 'ARIMAX (1,1,1)',
        'order': '(1,1,1)',
        'seasonal': None,
        'target': 'log_close',
        'color': '#ec4899'  # Pink
    },
    'lstm': {
        'model': MODELS_DIR / "lstm_best_compound+lags_log_return_model.pt",
        'scaler_X': MODELS_DIR / "lstm_best_compound+lags_log_return_scaler_X.joblib",
        'scaler_y': MODELS_DIR / "lstm_best_compound+lags_log_return_scaler_y.joblib",
        'display_name': 'LSTM B1',
        'order': 'B1',
        'target': 'log_return',
        'input_size': 5,  # log_close + compound + lag1,2,3
        'sequence_length': 21,
        'color': '#f59e0b'  # Amber
    }
}

# Data paths
DATA_DIR = BASE_DIR / "data"
DATA_PATHS = {
    'historical_2020_2024': DATA_DIR / "finbert_2020-2024_results.csv",
    'historical_2025': DATA_DIR / "finbert_2025_results.csv",
    'live_data_cache': DATA_DIR / "live_data.csv"
}

# Cache directory
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# ============================================================================
# YAHOO FINANCE CONFIG
# ============================================================================

YAHOO_CONFIG = {
    'ticker': 'BTC-USD',
    'period': '1d',  # Daily data
    'interval': '1d',
    'cache_ttl': 3600,  # 1 hour in seconds
    'timeout': 10,  # API timeout in seconds
    'retry_attempts': 3,
    'retry_delay': 2  # seconds
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Refit window options (in days)
REFIT_WINDOWS = [1, 7, 14]
DEFAULT_REFIT_WINDOW = 7

# Forecast horizon
FORECAST_CONFIG = {
    'min_days': 7,
    'max_days': 90,
    'default_days': 30,
    'step': 7
}

# Features
FEATURE_COLS = {
    'exog': ['compound', 'compound_lag1', 'compound_lag2', 'compound_lag3'],
    'lstm_features': ['log_close', 'compound', 'compound_lag1', 'compound_lag2', 'compound_lag3']
}

# ============================================================================
# ALERT CONFIGURATION
# ============================================================================

ALERT_CONFIG = {
    'default_threshold': 5.0,  # 5% price change
    'min_threshold': 1.0,
    'max_threshold': 20.0,
    'step': 0.5,
    
    # Alert messages
    'messages': {
        'buy': "🚨 BTC turun {change:.1f}%! Consider buying opportunity",
        'sell': "🚀 BTC naik {change:.1f}%! Consider taking profit",
        'neutral': "ℹ️ BTC bergerak {change:.1f}%"
    },
    
    # Alert cooldown (prevent spam)
    'cooldown_seconds': 300,  # 5 minutes
}

# ============================================================================
# CHART CONFIGURATION
# ============================================================================

CHART_CONFIG = {
    'height': 500,
    'template': 'plotly_dark',
    
    # Colors
    'colors': {
        'actual': '#3b82f6',  # Blue
        'sarimax': '#a855f7',  # Purple
        'arimax': '#ec4899',   # Pink
        'lstm': '#f59e0b',     # Amber
        'confidence_band': 'rgba(168, 85, 247, 0.1)',
        'fill': 'rgba(59, 130, 246, 0.1)'
    },
    
    # Line styles
    'line_width': {
        'actual': 2,
        'prediction': 2
    },
    
    'line_dash': {
        'actual': 'solid',
        'prediction': 'dash'
    },
    
    # Layout
    'layout': {
        'plot_bgcolor': 'rgba(15, 23, 42, 0.5)',
        'paper_bgcolor': 'rgba(15, 23, 42, 0)',
        'font_color': '#e2e8f0',
        'xaxis_title': 'Date',
        'yaxis_title': 'Price (USD)',
        'hovermode': 'x unified',
        'showlegend': True,
        'legend_x': 0.01,
        'legend_y': 0.99
    },
    
    # Historical data lookback for chart
    'lookback_days': 90
}

# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

EXPORT_CONFIG = {
    'filename_template': 'btc_predictions_{date}.csv',
    'date_format': '%Y%m%d',
    
    # CSV columns
    'columns': [
        'Date',
        'Actual_Price',
        'SARIMAX_Pred',
        'ARIMAX_Pred',
        'LSTM_Pred',
        'Sentiment_Score'
    ],
    
    # Optional columns (if model not selected)
    'optional_columns': ['SARIMAX_Pred', 'ARIMAX_Pred', 'LSTM_Pred'],
    
    # Number format
    'decimal_places': 2
}

# ============================================================================
# UI CONFIGURATION
# ============================================================================

UI_CONFIG = {
    'page_title': 'Bitcoin AI Trading Terminal',
    'page_icon': '₿',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded',
    
    # Auto-refresh
    'auto_refresh_interval': 300,  # 5 minutes in seconds
    'auto_refresh_enabled': True,
    
    # Empty state message
    'empty_state_message': """
        ### 📊 Select models to start
        
        Choose one or more models from the sidebar to generate predictions.
    """,
    
    # Model status badges
    'accuracy_badges': {
        'high': {'label': 'High', 'emoji': '✅', 'threshold': 2.0},
        'medium': {'label': 'Medium', 'emoji': '⚠️', 'threshold': 5.0},
        'low': {'label': 'Low', 'emoji': '❌', 'threshold': float('inf')}
    }
}

# ============================================================================
# CUSTOM CSS
# ============================================================================

CUSTOM_CSS = """
<style>
    /* Main container */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    /* Metrics */
    .stMetric {
        background: rgba(30, 41, 59, 0.5);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #475569;
    }
    .stMetric label {
        color: #94a3b8 !important;
        font-size: 14px !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #f1f5f9 !important;
        font-size: 24px !important;
        font-weight: 600 !important;
    }
    .stMetric [data-testid="stMetricDelta"] {
        font-size: 14px !important;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.95);
        border-right: 1px solid #475569;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #ea580c 0%, #c2410c 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(249, 115, 22, 0.4);
    }
    
    /* Model comparison cards */
    .model-card {
        background: rgba(30, 41, 59, 0.5);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #475569;
        transition: all 0.3s ease;
    }
    .model-card:hover {
        border-color: #f97316;
        box-shadow: 0 4px 12px rgba(249, 115, 22, 0.3);
    }
    .model-card h4 {
        color: #f97316;
        margin-bottom: 10px;
    }
    .model-card .metric-row {
        display: flex;
        justify-content: space-between;
        margin-bottom: 8px;
        color: #94a3b8;
    }
    .model-card .metric-value {
        color: #f1f5f9;
        font-weight: 600;
    }
    
    /* Alert boxes */
    .alert-buy {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
        font-weight: bold;
        font-size: 18px;
        margin: 20px 0;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.4);
    }
    .alert-sell {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
        font-weight: bold;
        font-size: 18px;
        margin: 20px 0;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.4);
    }
    .alert-neutral {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
        font-weight: bold;
        font-size: 18px;
        margin: 20px 0;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.4);
    }
    
    /* Header */
    .header-container {
        text-align: center;
        padding: 20px 0 30px 0;
        margin-bottom: 20px;
    }
    .header-title {
        color: #f97316;
        font-size: 3em;
        font-weight: 700;
        margin-bottom: 5px;
        text-shadow: 0 2px 10px rgba(249, 115, 22, 0.3);
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1em;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #64748b;
        padding: 30px 20px;
        margin-top: 40px;
        border-top: 1px solid #475569;
    }
    .footer p {
        margin: 5px 0;
        font-size: 14px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(30, 41, 59, 0.5);
        border-radius: 8px;
        border: 1px solid #475569;
    }
    
    /* Divider */
    hr {
        border-color: #475569;
        margin: 30px 0;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    ::-webkit-scrollbar-track {
        background: #1e293b;
    }
    ::-webkit-scrollbar-thumb {
        background: #475569;
        border-radius: 5px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #64748b;
    }
</style>
"""

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '[%(asctime)s] %(levelname)s - %(message)s',
    'date_format': '%Y-%m-%d %H:%M:%S',
    'file': 'dashboard.log',
    'max_bytes': 10485760,  # 10MB
    'backup_count': 5
}

# ============================================================================
# VALIDATION
# ============================================================================

def validate_config():
    """Validate configuration on import"""
    
    # Check if model files exist
    for model_name, paths in MODEL_PATHS.items():
        if 'model' in paths and not paths['model'].exists():
            print(f"⚠️ Warning: {model_name} model file not found at {paths['model']}")
    
    # Check if data files exist
    for data_name, path in DATA_PATHS.items():
        if 'cache' not in data_name and not path.exists():
            print(f"⚠️ Warning: {data_name} data file not found at {path}")
    
    # Create necessary directories
    CACHE_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

# Run validation on import
validate_config()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_cache_path(model_name, refit_window):
    """Get cache file path for model predictions"""
    return CACHE_DIR / f"{model_name}_{refit_window}d.pkl"

def get_export_filename():
    """Generate export filename with current date"""
    from datetime import datetime
    date_str = datetime.now().strftime(EXPORT_CONFIG['date_format'])
    return EXPORT_CONFIG['filename_template'].format(date=date_str)

def get_model_color(model_name):
    """Get chart color for model"""
    return MODEL_PATHS.get(model_name, {}).get('color', '#94a3b8')

def get_accuracy_badge(mape):
    """Get accuracy badge based on MAPE"""
    for level, config in UI_CONFIG['accuracy_badges'].items():
        if mape < config['threshold']:
            return config
    return UI_CONFIG['accuracy_badges']['low']

# ============================================================================
# EXPORTS
# ============================================================================

__all__ = [
    'MODEL_PATHS',
    'DATA_PATHS',
    'CACHE_DIR',
    'YAHOO_CONFIG',
    'REFIT_WINDOWS',
    'DEFAULT_REFIT_WINDOW',
    'FORECAST_CONFIG',
    'FEATURE_COLS',
    'ALERT_CONFIG',
    'CHART_CONFIG',
    'EXPORT_CONFIG',
    'UI_CONFIG',
    'CUSTOM_CSS',
    'LOGGING_CONFIG',
    'get_cache_path',
    'get_export_filename',
    'get_model_color',
    'get_accuracy_badge'
]