"""
Bitcoin AI Trading Dashboard - MAIN APPLICATION
================================================
Complete refactored dashboard with real trader experience

Author: Andrew Thesis  
Date: January 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time

# Import modules
from config import (
    UI_CONFIG, CHART_CONFIG, ALERT_CONFIG, FORECAST_CONFIG,
    REFIT_WINDOWS, DEFAULT_REFIT_WINDOW, CUSTOM_CSS,
    get_model_color
)
from data_fetcher import (
    get_merged_dataset, get_latest_price, get_market_status
)
from model_predictor import (
    load_all_predictors, get_predictions
)
from pg_predictor import get_pg_predictions
from utils.metrics import (
    calculate_all_metrics, format_metric
)
from utils.alerts import (
    check_price_alert, should_show_alert, display_alert, AlertHistory
)
from utils.export import (
    quick_export_csv, create_download_button
)

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title=UI_CONFIG['page_title'],
    page_icon=UI_CONFIG['page_icon'],
    layout=UI_CONFIG['layout'],
    initial_sidebar_state=UI_CONFIG['initial_sidebar_state']
)

# Apply custom CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================

def init_session_state():
    """Initialize all session state variables"""
    
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.predictors = None
        st.session_state.df_data = None
        st.session_state.selected_models = []
        st.session_state.refit_window = DEFAULT_REFIT_WINDOW
        st.session_state.forecast_days = FORECAST_CONFIG['default_days']
        st.session_state.alert_threshold = ALERT_CONFIG['default_threshold']
        st.session_state.auto_refresh = False  # Start disabled
        st.session_state.last_alert_time = None
        st.session_state.alert_history = AlertHistory()
        st.session_state.last_price = None
        st.session_state.live_price_info = None

# ============================================================================
# RESOURCE LOADING
# ============================================================================

@st.cache_resource
def load_models():
    """Load all model predictors (cached)"""
    return load_all_predictors()

@st.cache_data(ttl=300)  # Cache hanya 5 menit agar data selalu update
def load_data():
    """Load merged dataset (cached for 5 minutes)"""
    return get_merged_dataset()

@st.cache_data(ttl=60)  # Cache hanya 1 menit untuk live price
def load_live_price():
    """Load live price (cached for 1 minute)"""
    return get_latest_price()

# ============================================================================
# SIDEBAR
# ============================================================================

def render_sidebar():
    """Render sidebar with all controls"""
    
    with st.sidebar:
        # Logo & Title
        st.markdown("""
        <div style='text-align: center; padding: 20px 0;'>
            <h2 style='color: #f97316; margin: 0;'>₿ Bitcoin AI</h2>
            <p style='color: #94a3b8; font-size: 14px; margin: 5px 0;'>Trading Terminal</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Live Price Display
        st.markdown("### 💰 Live Price")
        
        price_info = st.session_state.live_price_info
        if price_info and price_info.get('price') is not None:
            price = price_info['price']
            change_pct = price_info.get('change_pct', 0) or 0
            is_cached = price_info.get('is_cached', False)
            
            # Color based on change
            color = '#10b981' if change_pct > 0 else '#ef4444' if change_pct < 0 else '#94a3b8'
            arrow = '↑' if change_pct > 0 else '↓' if change_pct < 0 else '→'
            
            if is_cached:
                live_indicator = '📡 Cached'
            else:
                live_indicator = '<span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background-color: #10b981; margin-right: 5px;"></span>Live'
            
            st.markdown(f"""
            <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; margin-bottom: 15px;'>
                <div style='font-size: 24px; font-weight: bold; color: #f1f5f9;'>${price:,.2f}</div>
                <div style='font-size: 16px; color: {color}; margin-top: 5px;'>
                    {arrow} {abs(change_pct):.2f}%
                </div>
                <div style='font-size: 12px; color: #64748b; margin-top: 5px; display: flex; align-items: center; gap: 5px;'>
                    {live_indicator}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Fallback: coba ambil dari df_data
            if st.session_state.df_data is not None and len(st.session_state.df_data) > 0:
                last_price = st.session_state.df_data['Close'].iloc[-1]
                prev_price = st.session_state.df_data['Close'].iloc[-2] if len(st.session_state.df_data) > 1 else last_price
                change_pct = ((last_price - prev_price) / prev_price) * 100
                color = '#10b981' if change_pct > 0 else '#ef4444' if change_pct < 0 else '#94a3b8'
                arrow = '↑' if change_pct > 0 else '↓' if change_pct < 0 else '→'
                
                st.markdown(f"""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; margin-bottom: 15px;'>
                    <div style='font-size: 24px; font-weight: bold; color: #f1f5f9;'>${last_price:,.2f}</div>
                    <div style='font-size: 16px; color: {color}; margin-top: 5px;'>
                        {arrow} {abs(change_pct):.2f}%
                    </div>
                    <div style='font-size: 12px; color: #64748b; margin-top: 5px;'>
                        📡 Historical
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("⚠️ Price data unavailable")
        
        st.markdown("---")
        
        # Model Selection
        st.markdown("### 🤖 Model Selection")
        
        # Check which models are available
        # Note: We use pg.py for predictions, so all models are always available
        # But we also check predictors for pre-trained models
        available_models = []
        
        # Always add LSTM since pg.py can train it on the fly
        available_models.append('LSTM')
        
        # Add SARIMAX and ARIMAX if predictors loaded, or always add them since pg.py can train them
        if st.session_state.predictors:
            if 'sarimax' in st.session_state.predictors:
                if 'SARIMAX' not in available_models:
                    available_models.append('SARIMAX')
            if 'arimax' in st.session_state.predictors:
                if 'ARIMAX' not in available_models:
                    available_models.append('ARIMAX')
        else:
            # If predictors not loaded, still add models since pg.py can train them
            if 'SARIMAX' not in available_models:
                available_models.append('SARIMAX')
            if 'ARIMAX' not in available_models:
                available_models.append('ARIMAX')
        
        if available_models:
            selected = st.multiselect(
                "Choose models:",
                options=available_models,
                default=st.session_state.selected_models,
                key='model_selector',
                help="Select one or more models to generate predictions. Models will be trained on-the-fly using walk-forward validation."
            )
            st.session_state.selected_models = selected
        else:
            st.error("❌ No models available")
        
        st.markdown("---")
        
        # Refit Window
        st.markdown("### 🔄 Refit Window")
        refit = st.selectbox(
            "Select refit window:",
            options=REFIT_WINDOWS,
            index=REFIT_WINDOWS.index(st.session_state.refit_window),
            format_func=lambda x: f"{x} day{'s' if x > 1 else ''}",
            key='refit_selector',
            help="Pre-computed predictions with different refit windows"
        )
        st.session_state.refit_window = refit
        
        st.markdown("---")
        
        # Forecast Horizon
        st.markdown("### 📅 Forecast Horizon")
        forecast_days = st.slider(
            "Days to forecast:",
            min_value=FORECAST_CONFIG['min_days'],
            max_value=FORECAST_CONFIG['max_days'],
            value=st.session_state.forecast_days,
            step=FORECAST_CONFIG['step'],
            key='forecast_slider',
            help="Number of days to predict into the future"
        )
        st.session_state.forecast_days = forecast_days
        
        st.markdown("---")
        
        # Alert Threshold
        st.markdown("### 🚨 Alert Settings")
        alert_threshold = st.slider(
            "Price alert threshold (%):",
            min_value=ALERT_CONFIG['min_threshold'],
            max_value=ALERT_CONFIG['max_threshold'],
            value=st.session_state.alert_threshold,
            step=ALERT_CONFIG['step'],
            key='alert_slider',
            help="Trigger alert when price moves by this percentage"
        )
        st.session_state.alert_threshold = alert_threshold
        
        st.markdown("---")
        
        # Auto Refresh Toggle
        st.markdown("### ⚡ Auto Refresh")
        auto_refresh = st.toggle(
            "Enable auto-refresh",
            value=st.session_state.auto_refresh,
            key='auto_refresh_toggle',
            help="Automatically refresh data every 5 minutes"
        )
        st.session_state.auto_refresh = auto_refresh
        
        if auto_refresh:
            st.info(f"🔄 Refreshing every {UI_CONFIG['auto_refresh_interval']//60} min")
        
        st.markdown("---")
        
        # Reload Models Button
        if st.button("🔄 Reload Models", use_container_width=True):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.session_state.predictors = None
            st.session_state.df_data = None
            st.rerun()
        
        st.markdown("---")
        
        # Model Status
        st.markdown("### 📊 Model Status")
        
        # Always show all 3 models since we use pg.py for training on-the-fly
        model_status_list = [
            {'key': 'sarimax', 'name': 'SARIMAX (1,1,0)(0,0,0,7)', 'display_name': 'SARIMAX (1,1,0)(0,0,0,7)'},
            {'key': 'arimax', 'name': 'ARIMAX (1,1,1)', 'display_name': 'ARIMAX (1,1,1)'},
            {'key': 'lstm', 'name': 'LSTM B1', 'display_name': 'LSTM B1'}
        ]
        
        for model_info in model_status_list:
            model_key = model_info['key']
            model_name = model_info['display_name']
            
            # Check if model is in predictors (pre-trained models)
            if st.session_state.predictors and model_key in st.session_state.predictors:
                predictor = st.session_state.predictors[model_key]
                info = predictor.get_info()
                status_emoji = '✅' if predictor.is_loaded else '❌'
                
                # Get metrics if available
                if hasattr(predictor, 'config') and 'metrics' in predictor.config:
                    metrics = predictor.config['metrics']
                    test_rmse = metrics.get('Test_RMSE', 'N/A')
                    test_mape = metrics.get('Test_MAPE', 'N/A')
                    
                    if isinstance(test_rmse, (int, float)):
                        st.metric(
                            label=f"{status_emoji} {model_name}",
                            value=f"RMSE: {test_rmse:.0f}",
                            delta=f"{test_mape:.2f}% MAPE" if isinstance(test_mape, (int, float)) else None
                        )
                    else:
                        st.metric(label=f"{status_emoji} {model_name}", value="Loaded")
                else:
                    st.metric(label=f"{status_emoji} {model_name}", value="Ready")
            else:
                # Model not in predictors, but available via pg.py (train on-the-fly)
                st.metric(label=f"✅ {model_name}", value="Ready")

# ============================================================================
# MAIN CONTENT
# ============================================================================

def render_header_metrics():
    """Render header metrics row"""
    
    col1, col2, col3, col4 = st.columns(4)
    
    price_info = st.session_state.live_price_info
    
    with col1:
        if price_info and price_info.get('price') is not None:
            price = price_info['price']
            change_pct = price_info.get('change_pct', 0) or 0
            # Color based on change
            delta_color = '#10b981' if change_pct > 0 else '#ef4444' if change_pct < 0 else '#94a3b8'
            arrow = '↑' if change_pct > 0 else '↓' if change_pct < 0 else '→'
            
            st.markdown(f"""
            <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Current Price</div>
                <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>${price:,.2f}</div>
                <div style='font-size: 0.875rem; color: {delta_color};'>
                    {arrow} {abs(change_pct):.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Fallback: coba ambil dari df_data
            if st.session_state.df_data is not None and len(st.session_state.df_data) > 0:
                last_price = st.session_state.df_data['Close'].iloc[-1]
                st.markdown(f"""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                    <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Current Price</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>${last_price:,.2f}</div>
                    <div style='font-size: 0.875rem; color: #94a3b8;'>Historical</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                    <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Current Price</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9;'>N/A</div>
                </div>
                """, unsafe_allow_html=True)
    
    with col2:
        if st.session_state.df_data is not None and 'compound' in st.session_state.df_data.columns:
            sentiment = st.session_state.df_data['compound'].iloc[-1]
            sentiment_pct = sentiment * 100
            # Sentiment negatif = red down arrow, positif = green up arrow
            if sentiment > 0:
                # Positive: green up arrow
                st.markdown(f"""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                    <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Sentiment Score</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>{sentiment_pct:.1f}%</div>
                    <div style='font-size: 0.875rem; color: #10b981;'>
                        ↑ Positive
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Negative: red down arrow
                st.markdown(f"""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                    <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Sentiment Score</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>{sentiment_pct:.1f}%</div>
                    <div style='font-size: 0.875rem; color: #ef4444;'>
                        ↓ Negative
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Sentiment Score</div>
                <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9;'>N/A</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col3:
        if price_info:
            is_live = not price_info['is_cached']
            # Live menggunakan ball (bulat) di dalam card metric
            if is_live:
                # Live menggunakan ball (bulat) di dalam card
                st.markdown(f"""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                    <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Last Update</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>{datetime.now().strftime("%H:%M:%S")}</div>
                    <div style='display: flex; align-items: center; gap: 5px;'>
                        <span style='display: inline-block; width: 8px; height: 8px; border-radius: 50%; background-color: #10b981;'></span>
                        <span style='font-size: 0.875rem; color: #10b981;'>Live</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                    <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Last Update</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>{datetime.now().strftime("%H:%M:%S")}</div>
                    <div style='font-size: 0.875rem; color: #94a3b8;'>Cached</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
                <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Last Update</div>
                <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9;'>N/A</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col4:
        selected_count = len(st.session_state.selected_models)
        # Jika Live sudah menggunakan green, jangan gunakan green untuk models
        is_live = price_info and not price_info.get('is_cached', False)
        # Gunakan warna abu-abu jika Live sudah green
        delta_color = '#94a3b8' if is_live else '#10b981'
        
        st.markdown(f"""
        <div style='background: rgba(30, 41, 59, 0.5); padding: 15px; border-radius: 10px; border: 1px solid #475569; min-height: 100px;'>
            <div style='font-size: 0.875rem; color: #94a3b8; margin-bottom: 0.5rem;'>Active Models</div>
            <div style='font-size: 1.5rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.5rem;'>{selected_count}</div>
            <div style='font-size: 0.875rem; color: {delta_color};'>
                {selected_count}/3 models
            </div>
        </div>
        """, unsafe_allow_html=True)

def render_price_alerts():
    """Check and render price alerts"""
    
    price_info = st.session_state.live_price_info
    
    if price_info and price_info['price'] and st.session_state.last_price:
        alert_info = check_price_alert(
            price_info['price'],
            st.session_state.last_price,
            st.session_state.alert_threshold
        )
        
        if alert_info and should_show_alert(alert_info, st.session_state.last_alert_time):
            display_alert(alert_info)
            st.session_state.last_alert_time = datetime.now()
            st.session_state.alert_history.add(alert_info)
    
    # Update last price
    if price_info and price_info['price']:
        st.session_state.last_price = price_info['price']

def render_prediction_chart(predictions_dict):
    """Render interactive prediction chart"""
    
    st.markdown("### 📈 Price Prediction Chart")
    
    df = st.session_state.df_data
    
    # Pastikan menggunakan data terbaru - ambil dari tail dengan lookback_days
    # Tapi pastikan data terbaru dari Yahoo Finance sudah masuk
    historical = df.tail(CHART_CONFIG['lookback_days']).copy()
    
    # Generate forecast dates mulai dari tanggal terakhir di dataset
    last_date = historical['Date'].iloc[-1]
    
    # Pastikan last_date adalah tanggal terbaru (hari ini atau kemarin)
    # Jika data terbaru belum masuk, gunakan tanggal hari ini sebagai referensi
    today = datetime.now().date()
    last_date_obj = pd.to_datetime(last_date).date() if isinstance(last_date, (str, pd.Timestamp)) else last_date.date() if hasattr(last_date, 'date') else last_date
    
    # Jika last_date lebih dari 2 hari yang lalu, mungkin data belum update
    # Tapi tetap gunakan last_date dari data untuk konsistensi
    forecast_dates = [last_date + timedelta(days=i+1) for i in range(st.session_state.forecast_days)]
    
    # Create plotly figure
    fig = go.Figure()
    
    # Historical price
    fig.add_trace(go.Scatter(
        x=historical['Date'],
        y=historical['Close'],
        mode='lines',
        name='Actual Price',
        line=dict(color=CHART_CONFIG['colors']['actual'], width=CHART_CONFIG['line_width']['actual']),
        fill='tonexty',
        fillcolor=CHART_CONFIG['colors']['fill']
    ))
    
    # Tambahkan data aktual terbaru yang sudah masuk dari Yahoo Finance (jika ada)
    # untuk periode forecast yang sudah lewat
    actual_in_forecast_period = []
    actual_dates_in_forecast = []
    
    for forecast_date in forecast_dates:
        # Cek apakah tanggal ini sudah ada di dataset (data terbaru dari Yahoo Finance)
        matching_dates = df[df['Date'].dt.date == forecast_date.date()]
        if not matching_dates.empty:
            actual_in_forecast_period.append(float(matching_dates['Close'].iloc[-1]))
            actual_dates_in_forecast.append(forecast_date)
    
    # Jika ada data aktual di periode forecast, tambahkan ke chart
    if actual_in_forecast_period:
        fig.add_trace(go.Scatter(
            x=actual_dates_in_forecast,
            y=actual_in_forecast_period,
            mode='markers+lines',
            name='Actual (Latest)',
            line=dict(color=CHART_CONFIG['colors']['actual'], width=2),
            marker=dict(size=6, color=CHART_CONFIG['colors']['actual'])
        ))
    
    # Add predictions for each selected model
    for model_key, predictions in predictions_dict.items():
        model_name = model_key.upper()
        color = get_model_color(model_key)
        
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=predictions,
            mode='lines',
            name=model_name,
            line=dict(
                color=color,
                width=CHART_CONFIG['line_width']['prediction'],
                dash=CHART_CONFIG['line_dash']['prediction']
            )
        ))
    
    # Update layout
    fig.update_layout(
        template=CHART_CONFIG['template'],
        height=CHART_CONFIG['height'],
        xaxis_title=CHART_CONFIG['layout']['xaxis_title'],
        yaxis_title=CHART_CONFIG['layout']['yaxis_title'],
        hovermode=CHART_CONFIG['layout']['hovermode'],
        plot_bgcolor=CHART_CONFIG['layout']['plot_bgcolor'],
        paper_bgcolor=CHART_CONFIG['layout']['paper_bgcolor'],
        font=dict(color=CHART_CONFIG['layout']['font_color']),
        showlegend=CHART_CONFIG['layout']['showlegend'],
        legend=dict(
            x=CHART_CONFIG['layout']['legend_x'],
            y=CHART_CONFIG['layout']['legend_y']
        ),
        # Enable zoom and pan
        dragmode='zoom',
        xaxis=dict(
            rangeslider=dict(visible=True),
            type='date'
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)

def render_model_comparison(predictions_dict):
    """Render model comparison cards (dynamic columns)"""
    
    st.markdown("---")
    st.markdown("### 🎯 Model Performance Comparison")
    
    num_models = len(predictions_dict)
    
    if num_models == 0:
        st.info(UI_CONFIG['empty_state_message'])
        return
    
    # Create dynamic columns - hanya untuk model yang dipilih
    cols = st.columns(num_models)
    
    predictors = st.session_state.predictors
    df = st.session_state.df_data
    refit_window = st.session_state.refit_window
    
    # Iterate hanya model yang ada di predictions_dict (yang dipilih user)
    col_idx = 0
    for model_key in predictions_dict.keys():
        if model_key in predictors:
            predictor = predictors[model_key]
            info = predictor.get_info()
            predictions = predictions_dict[model_key]
            
            # Hitung metrics secara real-time berdasarkan data terbaru dan refit window
            # Gunakan data dari refit_window hari terakhir untuk validasi
            test_rmse = np.nan
            test_mae = np.nan
            test_mape = np.nan
            
            try:
                from utils.metrics import calculate_all_metrics
                
                # Ambil data terbaru untuk validasi (refit_window hari terakhir)
                # Tapi hanya jika ada cukup data dan data terbaru sudah masuk
                if len(df) >= refit_window + 10:  # Butuh minimal refit_window + buffer
                    # Data aktual untuk validasi (refit_window hari terakhir)
                    validation_data = df.tail(refit_window).copy()
                    actual_prices = validation_data['Close'].values
                    
                    # Pastikan ada data aktual yang valid
                    if not np.isnan(actual_prices).all() and len(actual_prices) > 0:
                        # Generate predictions untuk periode yang sama (backtesting)
                        try:
                            # Gunakan data sebelum validation period untuk predict
                            train_data = df.iloc[:-refit_window].copy() if len(df) > refit_window else df.copy()
                            
                            # Pastikan train_data cukup untuk model
                            if len(train_data) > 0:
                                # Generate predictions untuk validation period
                                validation_predictions = predictor.predict(train_data, forecast_days=min(refit_window, len(actual_prices)))
                                
                                # Pastikan panjang predictions sama dengan actual
                                if len(validation_predictions) > len(actual_prices):
                                    validation_predictions = validation_predictions[:len(actual_prices)]
                                elif len(validation_predictions) < len(actual_prices):
                                    # Pad dengan NaN jika kurang
                                    padded = np.full(len(actual_prices), np.nan)
                                    padded[:len(validation_predictions)] = validation_predictions
                                    validation_predictions = padded
                                
                                # Hitung metrics jika predictions valid
                                if len(validation_predictions) == len(actual_prices) and not np.isnan(validation_predictions).all():
                                    # Filter out NaN values untuk perhitungan metrics
                                    mask = ~np.isnan(actual_prices) & ~np.isnan(validation_predictions)
                                    if mask.sum() > 0:
                                        metrics = calculate_all_metrics(actual_prices[mask], validation_predictions[mask])
                                        test_rmse = metrics['RMSE']
                                        test_mae = metrics['MAE']
                                        test_mape = metrics['MAPE']
                        except Exception as e:
                            print(f"[WARNING] Could not calculate real-time metrics for {model_key}: {str(e)}")
                            import traceback
                            traceback.print_exc()
                            # Fallback ke training metrics jika ada
                            pass
                
                # Jika metrics masih NaN, coba ambil dari training metrics
                if np.isnan(test_rmse):
                    if hasattr(predictor, 'config') and 'metrics' in predictor.config:
                        metrics = predictor.config['metrics']
                        test_rmse = metrics.get('Test_RMSE', np.nan)
                        test_mae = metrics.get('Test_MAE', np.nan)
                        test_mape = metrics.get('Test_MAPE', np.nan)
                    else:
                        # Coba load dari model file jika ada
                        try:
                            import joblib
                            model_path = predictor.config.get('model')
                            if model_path and model_path.exists():
                                model_data = joblib.load(model_path)
                                if isinstance(model_data, dict) and 'metrics' in model_data:
                                    metrics = model_data['metrics']
                                    test_rmse = metrics.get('Test_RMSE', np.nan)
                                    test_mae = metrics.get('Test_MAE', np.nan)
                                    test_mape = metrics.get('Test_MAPE', np.nan)
                        except:
                            pass
            except Exception as e:
                print(f"[WARNING] Error calculating metrics: {str(e)}")
            
            with cols[col_idx]:
                st.markdown(f"""
                <div class='model-card'>
                    <h4>{info['name']}</h4>
                    <p style='color: #94a3b8; font-size: 12px; margin-bottom: 15px;'>
                        {info['target']}
                    </p>
                    <div class='metric-row'>
                        <span>RMSE:</span>
                        <span class='metric-value'>{format_metric(test_rmse, 'RMSE')}</span>
                    </div>
                    <div class='metric-row'>
                        <span>MAE:</span>
                        <span class='metric-value'>{format_metric(test_mae, 'MAE')}</span>
                    </div>
                    <div class='metric-row'>
                        <span>MAPE:</span>
                        <span class='metric-value'>{format_metric(test_mape, 'MAPE')}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            col_idx += 1

def render_prediction_chart_pg(predictions_dict, forecast_dates, actual_prices_2025):
    """Render interactive prediction chart menggunakan data dari pg.py"""
    
    st.markdown("### 📈 Price Prediction Chart")
    
    df = st.session_state.df_data
    
    # Pastikan forecast_dates adalah datetime
    if len(forecast_dates) > 0:
        if not pd.api.types.is_datetime64_any_dtype(pd.Series(forecast_dates)):
            forecast_dates = pd.to_datetime(forecast_dates)
    
    # Get last date from historical data (2020-2024)
    # PASTIKAN HANYA MENGGUNAKAN DATA 2020-2024 UNTUK HISTORICAL CHART
    if df is not None and len(df) > 0:
        # Pastikan Date column adalah datetime
        if not pd.api.types.is_datetime64_any_dtype(df['Date']):
            df['Date'] = pd.to_datetime(df['Date'])
        
        # FILTER HANYA DATA 2020-2024 (tidak termasuk 2025 atau lebih baru)
        # Gunakan filter berdasarkan tahun untuk memastikan hanya 2020-2024
        historical = df[df['Date'].dt.year < 2025].copy()
        
        # Jika ada forecast dates, pastikan historical tidak melewati tanggal pertama forecast
        if len(forecast_dates) > 0:
            first_forecast_date = pd.Timestamp(forecast_dates[0])
            # Pastikan historical tidak melewati forecast date
            historical = historical[historical['Date'] < first_forecast_date].copy()
        
        # Ambil last N days untuk display (dari data 2020-2024 saja)
        if len(historical) > 0:
            historical = historical.tail(CHART_CONFIG['lookback_days']).copy()
            last_historical_date = pd.Timestamp(historical['Date'].max())
        else:
            # Fallback: jika tidak ada data 2020-2024, coba ambil dari semua data tapi filter tahun
            df_filtered = df[df['Date'].dt.year < 2025].copy()
            if len(df_filtered) > 0:
                historical = df_filtered.tail(CHART_CONFIG['lookback_days']).copy()
                last_historical_date = pd.Timestamp(historical['Date'].max())
            else:
                historical = pd.DataFrame()
                last_historical_date = None
    else:
        last_historical_date = None
        historical = pd.DataFrame()
    
    # Create plotly figure
    fig = go.Figure()
    
    # Historical actual price (dari data yang sudah ada) - DITAMPILKAN DI BELAKANG
    if len(historical) > 0:
        fig.add_trace(go.Scatter(
            x=historical['Date'],
            y=historical['Close'],
            mode='lines',
            name='Actual Price (Historical)',
            line=dict(color=CHART_CONFIG['colors']['actual'], width=CHART_CONFIG['line_width']['actual']),
            fill='tonexty',
            fillcolor=CHART_CONFIG['colors']['fill'],
            legendrank=1000  # Show at bottom of legend
        ))
    
    # Determine which dates have actual prices (already occurred) vs future predictions
    today = pd.Timestamp.now().normalize()
    
    # Initialize variables for collecting y values
    actual_dates = []
    actual_values = []
    
    # Separate actual prices (past) from predictions (future)
    if len(actual_prices_2025) > 0 and len(forecast_dates) > 0:
        # Find dates that have already occurred (have actual prices)
        for i, date in enumerate(forecast_dates[:len(actual_prices_2025)]):
            # Convert to comparable format
            date_ts = pd.Timestamp(date) if not isinstance(date, pd.Timestamp) else date
            
            # Only include if has actual price and date is before or equal to today
            if not np.isnan(actual_prices_2025[i]) and date_ts <= today:
                actual_dates.append(date_ts)
                actual_values.append(actual_prices_2025[i])
        
        # Show actual prices for dates that already occurred (as continuation of historical)
        if len(actual_dates) > 0:
            fig.add_trace(go.Scatter(
                x=actual_dates,
                y=actual_values,
                mode='markers+lines',
                name='Actual (2025)',
                line=dict(color=CHART_CONFIG['colors']['actual'], width=2),
                marker=dict(size=6, color=CHART_CONFIG['colors']['actual']),
                legendrank=999  # Show after historical
            ))
    
    # Add predictions for each selected model (for FUTURE dates only)
    for model_key, predictions in predictions_dict.items():
        model_name = model_key.upper()
        color = get_model_color(model_key)
        
        # Get prediction dates
        pred_dates = forecast_dates[:len(predictions)]
        
        # Filter predictions to only show FUTURE dates (after last historical date)
        future_pred_dates = []
        future_pred_values = []
        
        for i, date in enumerate(pred_dates):
            date_ts = pd.Timestamp(date) if not isinstance(date, pd.Timestamp) else date
            
            # Show prediction if date is AFTER last historical date (future forecast)
            if last_historical_date is None or date_ts > last_historical_date:
                future_pred_dates.append(date_ts)
                if i < len(predictions):
                    future_pred_values.append(predictions[i])
        
        # Only add trace if there are future predictions
        if len(future_pred_dates) > 0:
            fig.add_trace(go.Scatter(
                x=future_pred_dates,
                y=future_pred_values,
                mode='lines',
                name=f'{model_name} (Forecast)',
                line=dict(
                    color=color,
                    width=CHART_CONFIG['line_width']['prediction'],
                    dash=CHART_CONFIG['line_dash']['prediction']
                ),
                legendrank=100  # Show at top of legend (predictions are more important)
            ))
    
    # Add vertical line to separate historical and future predictions
    if last_historical_date is not None:
        # Get y range for the line - collect all y values from traces
        all_y_values = []
        if len(historical) > 0:
            all_y_values.extend(historical['Close'].tolist())
        
        # Collect from actual values if they exist
        if 'actual_values' in locals() and len(actual_values) > 0:
            all_y_values.extend(actual_values)
        
        # Collect from all predictions
        for model_key, predictions in predictions_dict.items():
            pred_dates = forecast_dates[:len(predictions)]
            for i, date in enumerate(pred_dates):
                date_ts = pd.Timestamp(date) if not isinstance(date, pd.Timestamp) else date
                if date_ts > last_historical_date and i < len(predictions):
                    if not np.isnan(predictions[i]):
                        all_y_values.append(predictions[i])
        
        if len(all_y_values) > 0:
            y_min = min(all_y_values) * 0.95  # Add some padding
            y_max = max(all_y_values) * 1.05
            
            fig.add_shape(
                type="line",
                x0=last_historical_date,
                x1=last_historical_date,
                y0=y_min,
                y1=y_max,
                line=dict(
                    color="#64748b",
                    width=2,
                    dash="dashdot"
                ),
                layer="below"
            )
            
            # Add annotation
            fig.add_annotation(
                x=last_historical_date,
                y=y_max * 0.98,
                text="Historical → Future",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#64748b",
                bgcolor="rgba(15, 23, 42, 0.8)",
                bordercolor="#64748b",
                borderwidth=1,
                font=dict(color="#94a3b8", size=10)
            )
    
    # Update layout
    fig.update_layout(
        template=CHART_CONFIG['template'],
        height=CHART_CONFIG['height'],
        xaxis_title=CHART_CONFIG['layout']['xaxis_title'],
        yaxis_title=CHART_CONFIG['layout']['yaxis_title'],
        hovermode=CHART_CONFIG['layout']['hovermode'],
        plot_bgcolor=CHART_CONFIG['layout']['plot_bgcolor'],
        paper_bgcolor=CHART_CONFIG['layout']['paper_bgcolor'],
        font=dict(color=CHART_CONFIG['layout']['font_color']),
        showlegend=CHART_CONFIG['layout']['showlegend'],
        legend=dict(
            x=CHART_CONFIG['layout']['legend_x'],
            y=CHART_CONFIG['layout']['legend_y']
        ),
        dragmode='zoom',
        xaxis=dict(
            rangeslider=dict(visible=True),
            type='date'
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)

def render_export_section_pg(predictions_dict, forecast_dates, actual_prices_2025):
    """Render export section menggunakan data dari pg.py"""
    
    st.markdown("---")
    st.markdown("### 📊 Export Predictions")
    
    if not predictions_dict:
        st.info("Select models to enable export")
        return
    
    # Pastikan forecast_dates adalah datetime
    if not pd.api.types.is_datetime64_any_dtype(pd.Series(forecast_dates)):
        forecast_dates = pd.to_datetime(forecast_dates)
    
    # Convert actual_prices_2025 ke numpy array
    actual_prices = np.array(actual_prices_2025) if actual_prices_2025 is not None else np.full(len(forecast_dates), np.nan)
    
    # Get sentiment scores - gunakan nilai terbaru yang tersedia
    df = st.session_state.df_data
    sentiment_scores = []
    last_sentiment = df['compound'].iloc[-1] if 'compound' in df.columns else 0.0
    
    for forecast_date in forecast_dates:
        # Cek apakah ada sentiment untuk tanggal ini
        matching_dates = df[df['Date'].dt.normalize() == pd.to_datetime(forecast_date).normalize()]
        if not matching_dates.empty and 'compound' in matching_dates.columns:
            sentiment_scores.append(float(matching_dates['compound'].iloc[-1]))
        else:
            # Gunakan last known sentiment
            sentiment_scores.append(last_sentiment)
    
    sentiment_scores = np.array(sentiment_scores)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"""
        <div style='background: rgba(30, 41, 59, 0.3); padding: 15px; border-radius: 8px;'>
            <p style='color: #94a3b8; margin: 0;'>
                📦 {len(forecast_dates)} rows • 
                {len(predictions_dict)} model{'s' if len(predictions_dict) > 1 else ''} • 
                Updated: {datetime.now().strftime('%H:%M:%S')}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        csv_bytes, filename = quick_export_csv(
            forecast_dates,
            actual_prices,
            predictions_dict,
            sentiment_scores
        )
        
        st.download_button(
            label="📥 Download CSV",
            data=csv_bytes,
            file_name=filename,
            mime='text/csv',
            use_container_width=True
        )

def render_export_section(predictions_dict):
    """Render export section"""
    
    st.markdown("---")
    st.markdown("### 📊 Export Predictions")
    
    if not predictions_dict:
        st.info("Select models to enable export")
        return
    
    df = st.session_state.df_data
    
    # Prepare data for export
    last_date = df['Date'].iloc[-1]
    forecast_dates = [last_date + timedelta(days=i+1) for i in range(st.session_state.forecast_days)]
    
    # Untuk actual prices, gunakan data yang sudah ada di dataset
    # Asumsi: hari ini adalah 30 Desember 2024, dan data 2025 sudah ada di dataset
    # Jadi kita bisa mengambil actual price dari dataset 2025 yang sudah ada
    actual_prices = []
    
    # Pastikan Date column adalah datetime
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'])
    
    # Pastikan df['Date'] sudah normalized untuk perbandingan
    df['Date_normalized'] = pd.to_datetime(df['Date']).dt.normalize()
    
    # Debug: print info tentang dataset
    print(f"[DEBUG] Dataset date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"[DEBUG] Dataset size: {len(df)} rows")
    print(f"[DEBUG] Last date in dataset: {df['Date'].max()}")
    print(f"[DEBUG] Forecast dates: {forecast_dates[0] if len(forecast_dates) > 0 else 'N/A'} to {forecast_dates[-1] if len(forecast_dates) > 0 else 'N/A'}")
    
    # Cek apakah ada data aktual untuk tanggal-tanggal forecast
    found_count = 0
    for i, forecast_date in enumerate(forecast_dates):
        # Normalize forecast_date untuk perbandingan
        if isinstance(forecast_date, pd.Timestamp):
            forecast_date_normalized = forecast_date.normalize()
        else:
            forecast_date_normalized = pd.to_datetime(forecast_date).normalize()
        
        # Cek apakah tanggal ini sudah ada di dataset (bisa dari historical atau live data)
        # Gunakan perbandingan yang lebih fleksibel (bisa dengan atau tanpa timezone)
        matching_dates = df[df['Date_normalized'] == forecast_date_normalized]
        
        if not matching_dates.empty:
            # Gunakan harga aktual jika ada
            actual_price = float(matching_dates['Close'].iloc[-1])
            actual_prices.append(actual_price)
            found_count += 1
            if i < 5:  # Print first 5 matches for debugging
                print(f"[DEBUG] Found actual price for {forecast_date_normalized}: ${actual_price:,.2f}")
        else:
            # Jika belum ada di dataset, gunakan NaN
            # Tapi ini seharusnya tidak terjadi jika data 2025 sudah ada
            actual_prices.append(np.nan)
            if i < 5:  # Print first 5 misses for debugging
                print(f"[DEBUG] No data found for {forecast_date_normalized}")
                # Cek apakah ada tanggal yang dekat (untuk debugging)
                date_diff = (df['Date_normalized'] - forecast_date_normalized).abs()
                closest_idx = date_diff.idxmin()
                closest_date = df.loc[closest_idx, 'Date_normalized']
                closest_diff = date_diff.loc[closest_idx]
                print(f"[DEBUG]   Closest date in dataset: {closest_date} (diff: {closest_diff.days} days)")
    
    # Convert to numpy array
    actual_prices = np.array(actual_prices)
    
    # Debug: print summary
    print(f"[DEBUG] Found {found_count}/{len(forecast_dates)} actual prices in dataset")
    
    # Clean up temporary column
    if 'Date_normalized' in df.columns:
        df.drop('Date_normalized', axis=1, inplace=True)
    
    # Get sentiment scores - gunakan nilai terbaru yang tersedia
    sentiment_scores = []
    last_sentiment = df['compound'].iloc[-1] if 'compound' in df.columns else 0.0
    
    for forecast_date in forecast_dates:
        # Cek apakah ada sentiment untuk tanggal ini
        matching_dates = df[df['Date'].dt.date == forecast_date.date()]
        if not matching_dates.empty and 'compound' in matching_dates.columns:
            sentiment_scores.append(float(matching_dates['compound'].iloc[-1]))
        else:
            # Gunakan last known sentiment
            sentiment_scores.append(last_sentiment)
    
    sentiment_scores = np.array(sentiment_scores)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"""
        <div style='background: rgba(30, 41, 59, 0.3); padding: 15px; border-radius: 8px;'>
            <p style='color: #94a3b8; margin: 0;'>
                📦 {len(forecast_dates)} rows • 
                {len(predictions_dict)} model{'s' if len(predictions_dict) > 1 else ''} • 
                Updated: {datetime.now().strftime('%H:%M:%S')}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Debug: print info sebelum export
        print(f"[DEBUG] Export - Forecast dates: {len(forecast_dates)}")
        print(f"[DEBUG] Export - Actual prices: {len(actual_prices)}, Non-NaN: {np.sum(~np.isnan(actual_prices))}")
        print(f"[DEBUG] Export - Predictions dict keys: {list(predictions_dict.keys())}")
        if len(actual_prices) > 0:
            print(f"[DEBUG] Export - Sample actual prices: {actual_prices[:5]}")
        
        csv_bytes, filename = quick_export_csv(
            forecast_dates,
            actual_prices,
            predictions_dict,
            sentiment_scores
        )
        
        st.download_button(
            label="📥 Download CSV",
            data=csv_bytes,
            file_name=filename,
            mime='text/csv',
            use_container_width=True
        )

def render_footer():
    """Render footer - hanya jika auto-refresh tidak aktif"""
    
    # Jangan tampilkan footer jika auto-refresh aktif
    if st.session_state.auto_refresh:
        return
    
    st.markdown("""
    <div class='footer'>
        <p>⚠️ This is a prediction model and should not be used as sole investment advice.</p>
        <p><strong>FASE 2 Models:</strong> SARIMAX (1,1,0)(0,0,0,7) | ARIMAX (1,1,1) | LSTM B1</p>
        <p>Always conduct your own research before making trading decisions.</p>
        <p style='margin-top: 10px; font-size: 12px; color: #475569;'>
            © 2025 Bitcoin AI Trading Terminal
        </p>
    </div>
    """, unsafe_allow_html=True)

def render_main_content():
    """Render main content area"""
    
    # Header
    st.markdown("""
    <div class='header-container'>
        <div class='header-title'>₿ Bitcoin AI Trading Terminal</div>
        <div class='header-subtitle'>FASE 2 - Top 3 Best Models</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Header metrics (always show)
    render_header_metrics()
    
    # Price alerts
    render_price_alerts()
    
    st.markdown("---")
    
    # Check if models are selected
    if not st.session_state.selected_models:
        # Show empty state with historical chart only
        st.markdown("### 📈 Historical Bitcoin Price")
        
        df = st.session_state.df_data
        if df is not None:
            # Pastikan Date column adalah datetime
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                df['Date'] = pd.to_datetime(df['Date'])
            
            # FILTER HANYA DATA 2020-2024 (tidak termasuk 2025 atau lebih baru)
            df_filtered = df[df['Date'].dt.year < 2025].copy()
            historical = df_filtered.tail(CHART_CONFIG['lookback_days']).copy()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=historical['Date'],
                y=historical['Close'],
                mode='lines',
                name='Bitcoin Price',
                line=dict(color=CHART_CONFIG['colors']['actual'], width=2),
                fill='tonexty',
                fillcolor=CHART_CONFIG['colors']['fill']
            ))
            
            fig.update_layout(
                template=CHART_CONFIG['template'],
                height=CHART_CONFIG['height'],
                xaxis_title='Date',
                yaxis_title='Price (USD)',
                plot_bgcolor=CHART_CONFIG['layout']['plot_bgcolor'],
                paper_bgcolor=CHART_CONFIG['layout']['paper_bgcolor'],
                font=dict(color=CHART_CONFIG['layout']['font_color']),
                dragmode='zoom',
                xaxis=dict(rangeslider=dict(visible=True), type='date')
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        st.info("👈 Select models from the sidebar to generate predictions")
        
        return
    
    # Generate predictions menggunakan fungsi training dari pg.py
    # Ini akan menghasilkan hasil yang sama persis dengan pg.py
    # Tambahkan loading indicator dengan progress bar
    import time as time_module
    
    # Progress bar dengan pesan queue dan persentase
    # Gunakan placeholder terpisah untuk progress bar dan status text (di luar container)
    progress_bar_placeholder = st.empty()
    status_text_placeholder = st.empty()
    
    # Buat progress bar dan status text sekali saja
    progress_bar_placeholder.progress(0)
    status_text_placeholder.markdown("**⏳ Please wait, you are in queue... (0%)**")
    
    def update_progress(current_progress, current_status):
        """Update progress bar dengan pesan queue dan persentase"""
        # Update progress bar (0-100%)
        progress_value = max(0.0, min(1.0, current_progress))  # Clamp antara 0-1
        
        # Update progress bar dan status text menggunakan placeholder yang sama
        progress_bar_placeholder.progress(progress_value)
        percent = int(progress_value * 100)
        status_text_placeholder.markdown(f"**⏳ Please wait, you are in queue... ({percent}%)**")
    
    # Initial update
    update_progress(0.05, "⏳ Please wait, you are in queue...")
    
    try:
        # Gunakan fungsi dari pg.py untuk mendapatkan prediksi yang sama
        # Pass progress callback untuk update real-time
        def progress_callback(prog, status_msg):
            """Callback untuk update progress dari pg_predictor"""
            update_progress(prog, status_msg)
        
        pg_results = get_pg_predictions(
            st.session_state.selected_models,
            st.session_state.forecast_days,
            progress_callback=progress_callback
        )
        
        # Update progress to 100%
        progress_bar_placeholder.progress(1.0)
        status_text_placeholder.markdown("**✅ Predictions generated successfully! (100%)**")
        # Clear progress bar setelah selesai
        time_module.sleep(1.0)
        progress_bar_placeholder.empty()
        status_text_placeholder.empty()
        
        # Convert ke format predictions_dict
        predictions_dict = {}
        if 'sarimax' in pg_results:
            predictions_dict['sarimax'] = pg_results['sarimax']
        if 'arimax' in pg_results:
            predictions_dict['arimax'] = pg_results['arimax']
        if 'lstm' in pg_results:
            predictions_dict['lstm'] = pg_results['lstm']
        
        if not predictions_dict:
            st.error("❌ No predictions generated. Check model status.")
            return
        
        # Update forecast dates dan actual prices dari pg_results
        forecast_dates = pg_results.get('dates_2025', [])
        actual_prices_2025 = pg_results.get('actual_2025', [])
        
        # Progress bar sudah di-clear di atas
        
        # Render chart dengan data dari pg.py
        render_prediction_chart_pg(predictions_dict, forecast_dates, actual_prices_2025)
        
        # Model comparison
        render_model_comparison(predictions_dict)
        
        # Export section dengan data dari pg.py
        render_export_section_pg(predictions_dict, forecast_dates, actual_prices_2025)
        
    except Exception as e:
        st.error(f"❌ Error generating predictions: {str(e)}")
        import traceback
        with st.expander("🔍 Error Details"):
            st.code(traceback.format_exc())

# ============================================================================
# AUTO REFRESH
# ============================================================================

def handle_auto_refresh():
    """Handle auto-refresh logic"""
    
    if st.session_state.auto_refresh:
        # Display countdown
        placeholder = st.empty()
        interval = UI_CONFIG['auto_refresh_interval']
        
        for remaining in range(interval, 0, -1):
            placeholder.info(f"🔄 Auto-refresh in {remaining} seconds...")
            time.sleep(1)
        
        placeholder.empty()
        
        # Clear all caches untuk memastikan data terbaru di-load
        load_data.clear()
        load_live_price.clear()
        st.cache_data.clear()
        st.rerun()

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application entry point"""
    
    # Initialize session state
    init_session_state()
    
    # Load resources
    with st.spinner('🔄 Loading resources...'):
        if st.session_state.predictors is None:
            st.session_state.predictors = load_models()
        
        # Selalu refresh data untuk memastikan menggunakan data terbaru dari Yahoo Finance
        # Clear cache jika auto-refresh aktif atau jika data belum ada
        if st.session_state.auto_refresh or st.session_state.df_data is None:
            # Clear cache untuk memaksa refresh data
            load_data.clear()
            load_live_price.clear()
        
        st.session_state.df_data = load_data()
        
        # Debug: print info tentang data yang di-load
        if st.session_state.df_data is not None:
            df_debug = st.session_state.df_data
            print(f"[DEBUG] Loaded dataset: {len(df_debug)} rows")
            print(f"[DEBUG] Date range: {df_debug['Date'].min()} to {df_debug['Date'].max()}")
            # Cek apakah ada data 2025
            if pd.api.types.is_datetime64_any_dtype(df_debug['Date']):
                df_2025_check = df_debug[df_debug['Date'].dt.year == 2025]
                if len(df_2025_check) > 0:
                    print(f"[DEBUG] Found {len(df_2025_check)} rows with year 2025")
                else:
                    print("[WARNING] No data found for year 2025 in loaded dataset!")
        
        # Load live price - selalu refresh
        try:
            st.session_state.live_price_info = load_live_price()
        except Exception as e:
            # Fallback jika gagal load live price
            st.session_state.live_price_info = None
            print(f"[WARNING] Failed to load live price: {str(e)}")
    
    # Check if resources loaded successfully
    if st.session_state.predictors is None or len(st.session_state.predictors) == 0:
        st.error("❌ Failed to load models. Check models_fase2/ directory.")
        st.info("💡 Click 'Reload Models' button in the sidebar.")
        
        with st.expander("🔍 Debug Information"):
            st.write("**Predictors:**", st.session_state.predictors)
            st.write("**Data loaded:**", st.session_state.df_data is not None)
        
        return
    
    if st.session_state.df_data is None:
        st.error("❌ Failed to load data. Check data/ directory.")
        return
    
    # Render UI
    render_sidebar()
    render_main_content()
    
    # Footer hanya muncul jika auto-refresh tidak aktif
    # (handle_auto_refresh akan menampilkan countdown, jadi footer tidak perlu)
    if not st.session_state.auto_refresh:
        render_footer()
    
    # Handle auto-refresh (at the end)
    if st.session_state.auto_refresh:
        handle_auto_refresh()

# ============================================================================
# RUN APP
# ============================================================================

# Only run main() if this file is executed directly
# If imported by app.py, app.py will call main() instead
if __name__ == "__main__":
    main()