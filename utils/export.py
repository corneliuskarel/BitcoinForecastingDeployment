"""
Bitcoin AI Trading Dashboard - Export Module
=============================================
CSV export functionality for predictions

Author: Andrew Thesis
Date: January 2025
"""

import pandas as pd
import numpy as np
from datetime import datetime
from io import BytesIO

from config import EXPORT_CONFIG, get_export_filename

# ============================================================================
# EXPORT PREPARATION
# ============================================================================

def prepare_export_dataframe(dates, actual_prices, predictions_dict, sentiment_scores=None):
    """
    Prepare DataFrame for export
    
    Args:
        dates: Array of dates
        actual_prices: Array of actual prices
        predictions_dict: Dict of {model_name: predictions_array}
        sentiment_scores: Optional array of sentiment scores
    
    Returns:
        DataFrame ready for export
    """
    
    # Pastikan actual_prices adalah array yang valid
    if actual_prices is None:
        actual_prices = np.full(len(dates), np.nan)
    elif len(actual_prices) == 0:
        actual_prices = np.full(len(dates), np.nan)
    elif len(actual_prices) != len(dates):
        # Pad atau truncate jika panjang tidak sama
        if len(actual_prices) < len(dates):
            padded = np.full(len(dates), np.nan)
            padded[:len(actual_prices)] = actual_prices
            actual_prices = padded
        else:
            actual_prices = actual_prices[:len(dates)]
    
    # Convert to numpy array untuk memastikan konsistensi
    actual_prices = np.array(actual_prices)
    
    # Create base DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Actual_Price': actual_prices
    })
    
    # Pastikan Actual_Price tidak semua NaN atau kosong
    if df['Actual_Price'].isna().all():
        print("[WARNING] All Actual_Price values are NaN in export DataFrame")
    
    # Add model predictions
    for model_name, predictions in predictions_dict.items():
        col_name = f"{model_name.upper()}_Pred"
        
        # Ensure predictions array matches length
        if len(predictions) < len(dates):
            # Pad with NaN
            padded = np.full(len(dates), np.nan)
            padded[-len(predictions):] = predictions
            df[col_name] = padded
        elif len(predictions) > len(dates):
            # Truncate
            df[col_name] = predictions[:len(dates)]
        else:
            df[col_name] = predictions
    
    # Add sentiment scores
    if sentiment_scores is not None:
        if len(sentiment_scores) < len(dates):
            padded = np.full(len(dates), np.nan)
            padded[:len(sentiment_scores)] = sentiment_scores
            df['Sentiment_Score'] = padded
        else:
            df['Sentiment_Score'] = sentiment_scores[:len(dates)]
    else:
        df['Sentiment_Score'] = np.nan
    
    # Format numbers
    decimal_places = EXPORT_CONFIG['decimal_places']
    
    # Round price columns
    price_cols = ['Actual_Price'] + [col for col in df.columns if '_Pred' in col]
    for col in price_cols:
        if col in df.columns:
            df[col] = df[col].round(decimal_places)
    
    # Round sentiment
    if 'Sentiment_Score' in df.columns:
        df['Sentiment_Score'] = df['Sentiment_Score'].round(4)
    
    # Format dates - pastikan tidak error jika ada NaN
    try:
        df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
    except Exception as e:
        print(f"[WARNING] Error formatting dates: {str(e)}")
        # Fallback: convert to string as-is
        df['Date'] = df['Date'].astype(str)
    
    # Pastikan Actual_Price column ada dan tidak dihapus
    if 'Actual_Price' not in df.columns:
        print("[ERROR] Actual_Price column missing after processing!")
        # Tambahkan kolom kosong jika hilang
        df['Actual_Price'] = np.nan
    
    # Reorder columns - PASTIKAN Actual_Price selalu ada
    cols = ['Date', 'Actual_Price']
    
    # Add model columns in order
    if 'SARIMAX_Pred' in df.columns:
        cols.append('SARIMAX_Pred')
    if 'ARIMAX_Pred' in df.columns:
        cols.append('ARIMAX_Pred')
    if 'LSTM_Pred' in df.columns:
        cols.append('LSTM_Pred')
    
    # Add sentiment
    if 'Sentiment_Score' in df.columns:
        cols.append('Sentiment_Score')
    
    # Pastikan semua kolom yang diperlukan ada
    missing_cols = [col for col in cols if col not in df.columns]
    if missing_cols:
        print(f"[WARNING] Missing columns in export: {missing_cols}")
        # Tambahkan kolom yang hilang dengan nilai NaN
        for col in missing_cols:
            df[col] = np.nan
    
    # Reorder - hanya ambil kolom yang ada
    available_cols = [col for col in cols if col in df.columns]
    df = df[available_cols]
    
    # Final check: pastikan Actual_Price ada
    if 'Actual_Price' not in df.columns:
        print("[ERROR] Actual_Price still missing after reorder!")
        # Tambahkan di posisi kedua
        df.insert(1, 'Actual_Price', np.nan)
    
    return df

# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================

def export_to_csv_string(df):
    """
    Convert DataFrame to CSV string
    
    Args:
        df: DataFrame to export
    
    Returns:
        str: CSV content as string
    """
    
    return df.to_csv(index=False)

def export_to_csv_bytes(df):
    """
    Convert DataFrame to CSV bytes (for download)
    
    Args:
        df: DataFrame to export
    
    Returns:
        bytes: CSV content as bytes
    """
    
    # Pastikan DataFrame tidak kosong
    if df.empty:
        print("[WARNING] DataFrame is empty in export_to_csv_bytes")
        return b'Date,Actual_Price\n'  # Return minimal CSV dengan header
    
    # Pastikan Actual_Price column ada
    if 'Actual_Price' not in df.columns:
        print("[WARNING] Actual_Price column missing in export DataFrame")
        print(f"Available columns: {list(df.columns)}")
        # Tambahkan kolom jika hilang
        df['Actual_Price'] = np.nan
    
    # Debug: print info tentang actual prices
    if 'Actual_Price' in df.columns:
        non_null_count = df['Actual_Price'].notna().sum()
        print(f"[DEBUG] Export: {non_null_count}/{len(df)} actual prices are not NaN")
        if non_null_count > 0:
            print(f"[DEBUG] Sample actual prices: {df['Actual_Price'].head().tolist()}")
        else:
            print(f"[DEBUG] All actual prices are NaN - this is normal for future forecast dates")
    
    # Generate CSV dengan encoding UTF-8
    # Gunakan na_rep='' untuk NaN (kosong) atau na_rep='NaN' untuk eksplisit
    # Tapi untuk Excel compatibility, lebih baik kosong
    csv_string = df.to_csv(index=False, na_rep='')
    
    # Pastikan CSV tidak kosong
    if not csv_string or len(csv_string.strip()) == 0:
        print("[ERROR] Generated CSV is empty!")
        return b'Date,Actual_Price\n'
    
    return csv_string.encode('utf-8')

def export_to_excel_bytes(df):
    """
    Convert DataFrame to Excel bytes (for download)
    
    Args:
        df: DataFrame to export
    
    Returns:
        bytes: Excel content as bytes
    """
    
    output = BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Predictions')
        
        # Auto-adjust column widths
        worksheet = writer.sheets['Predictions']
        for column in df:
            column_length = max(df[column].astype(str).map(len).max(), len(column))
            col_idx = df.columns.get_loc(column)
            worksheet.column_dimensions[chr(65 + col_idx)].width = column_length + 2
    
    return output.getvalue()

# ============================================================================
# ADVANCED EXPORT OPTIONS
# ============================================================================

def prepare_detailed_export(dates, actual_prices, predictions_dict, 
                           sentiment_scores=None, metrics_dict=None):
    """
    Prepare detailed export with metrics
    
    Args:
        dates: Array of dates
        actual_prices: Array of actual prices
        predictions_dict: Dict of {model_name: predictions_array}
        sentiment_scores: Optional sentiment scores
        metrics_dict: Optional dict of {model_name: metrics}
    
    Returns:
        DataFrame with predictions and summary statistics
    """
    
    # Get main predictions DataFrame
    df = prepare_export_dataframe(dates, actual_prices, predictions_dict, sentiment_scores)
    
    # Add prediction errors if we have actual prices
    for model_name in predictions_dict.keys():
        pred_col = f"{model_name.upper()}_Pred"
        error_col = f"{model_name.upper()}_Error"
        error_pct_col = f"{model_name.upper()}_Error_Pct"
        
        if pred_col in df.columns:
            # Absolute error
            df[error_col] = (df['Actual_Price'] - df[pred_col]).round(2)
            
            # Percentage error
            df[error_pct_col] = (
                ((df['Actual_Price'] - df[pred_col]) / df['Actual_Price']) * 100
            ).round(2)
    
    # Add summary metrics as separate sheet data if needed
    if metrics_dict:
        summary_data = {
            'Model': [],
            'RMSE': [],
            'MAE': [],
            'MAPE': []
        }
        
        for model_name, metrics in metrics_dict.items():
            summary_data['Model'].append(model_name.upper())
            summary_data['RMSE'].append(metrics.get('RMSE', np.nan))
            summary_data['MAE'].append(metrics.get('MAE', np.nan))
            summary_data['MAPE'].append(metrics.get('MAPE', np.nan))
        
        df.attrs['summary'] = pd.DataFrame(summary_data)
    
    return df

def export_to_excel_detailed(df, filename=None):
    """
    Export to Excel with multiple sheets (predictions + summary)
    
    Args:
        df: DataFrame with predictions
        filename: Optional filename
    
    Returns:
        bytes: Excel file content
    """
    
    output = BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        # Write predictions sheet
        df_predictions = df.drop([col for col in df.columns if '_Error' in col], errors='ignore')
        df_predictions.to_excel(writer, index=False, sheet_name='Predictions')
        
        # Write errors sheet if available
        error_cols = [col for col in df.columns if '_Error' in col or col == 'Date']
        if len(error_cols) > 1:
            df_errors = df[error_cols]
            df_errors.to_excel(writer, index=False, sheet_name='Errors')
        
        # Write summary sheet if available
        if hasattr(df, 'attrs') and 'summary' in df.attrs:
            df.attrs['summary'].to_excel(writer, index=False, sheet_name='Summary')
    
    return output.getvalue()

# ============================================================================
# METADATA
# ============================================================================

def add_export_metadata(df, model_info=None, config_info=None):
    """
    Add metadata to export DataFrame
    
    Args:
        df: DataFrame to export
        model_info: Dict of model information
        config_info: Dict of configuration settings
    
    Returns:
        DataFrame with metadata
    """
    
    # Create metadata dict
    metadata = {
        'Export_Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Total_Rows': len(df),
        'Date_Range': f"{df['Date'].iloc[0]} to {df['Date'].iloc[-1]}"
    }
    
    if model_info:
        metadata['Models'] = ', '.join(model_info.keys())
    
    if config_info:
        metadata.update(config_info)
    
    # Store metadata in DataFrame attributes
    df.attrs['metadata'] = metadata
    
    return df

# ============================================================================
# QUICK EXPORT (for Streamlit)
# ============================================================================

def quick_export_csv(dates, actual_prices, predictions_dict, sentiment_scores=None):
    """
    Quick export function for Streamlit download button
    
    Args:
        dates: Array of dates
        actual_prices: Array of actual prices
        predictions_dict: Dict of predictions
        sentiment_scores: Optional sentiment scores
    
    Returns:
        tuple: (csv_bytes, filename)
    """
    
    df = prepare_export_dataframe(dates, actual_prices, predictions_dict, sentiment_scores)
    csv_bytes = export_to_csv_bytes(df)
    filename = get_export_filename()
    
    return csv_bytes, filename

def quick_export_excel(dates, actual_prices, predictions_dict, 
                      sentiment_scores=None, metrics_dict=None):
    """
    Quick export Excel with summary
    
    Args:
        dates: Array of dates
        actual_prices: Array of actual prices
        predictions_dict: Dict of predictions
        sentiment_scores: Optional sentiment scores
        metrics_dict: Optional metrics dict
    
    Returns:
        tuple: (excel_bytes, filename)
    """
    
    df = prepare_detailed_export(dates, actual_prices, predictions_dict, 
                                 sentiment_scores, metrics_dict)
    excel_bytes = export_to_excel_detailed(df)
    filename = get_export_filename().replace('.csv', '.xlsx')
    
    return excel_bytes, filename

# ============================================================================
# STREAMLIT INTEGRATION
# ============================================================================

def create_download_button(st, dates, actual_prices, predictions_dict, 
                          sentiment_scores=None, file_format='csv'):
    """
    Create Streamlit download button
    
    Args:
        st: Streamlit module
        dates: Array of dates
        actual_prices: Array of actual prices
        predictions_dict: Dict of predictions
        sentiment_scores: Optional sentiment scores
        file_format: 'csv' or 'excel'
    
    Returns:
        bool: True if button clicked
    """
    
    if file_format == 'csv':
        csv_bytes, filename = quick_export_csv(dates, actual_prices, 
                                              predictions_dict, sentiment_scores)
        
        return st.download_button(
            label="📥 Download CSV",
            data=csv_bytes,
            file_name=filename,
            mime='text/csv',
            use_container_width=True
        )
    
    elif file_format == 'excel':
        excel_bytes, filename = quick_export_excel(dates, actual_prices, 
                                                   predictions_dict, sentiment_scores)
        
        return st.download_button(
            label="📥 Download Excel",
            data=excel_bytes,
            file_name=filename,
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            use_container_width=True
        )

# ============================================================================
# TESTING
# ============================================================================

def test_export():
    """Test export functions"""
    
    print("\n" + "="*60)
    print("Testing Export Module")
    print("="*60)
    
    # Sample data
    dates = pd.date_range('2025-01-01', periods=5)
    actual = [100, 110, 105, 115, 120]
    predictions = {
        'sarimax': [102, 108, 107, 113, 118],
        'arimax': [101, 109, 106, 114, 119]
    }
    sentiment = [0.5, 0.6, 0.4, 0.7, 0.5]
    
    # Test 1: Basic export
    print("\n1. Testing basic export:")
    df = prepare_export_dataframe(dates, actual, predictions, sentiment)
    print(f"   ✅ DataFrame created: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    # Test 2: CSV export
    print("\n2. Testing CSV export:")
    csv_bytes, filename = quick_export_csv(dates, actual, predictions, sentiment)
    print(f"   ✅ CSV generated: {len(csv_bytes)} bytes")
    print(f"   Filename: {filename}")
    
    # Test 3: Detailed export
    print("\n3. Testing detailed export:")
    metrics = {
        'sarimax': {'RMSE': 2.5, 'MAE': 2.0, 'MAPE': 1.9},
        'arimax': {'RMSE': 2.3, 'MAE': 1.9, 'MAPE': 1.8}
    }
    df_detailed = prepare_detailed_export(dates, actual, predictions, sentiment, metrics)
    print(f"   ✅ Detailed DataFrame: {df_detailed.shape}")
    print(f"   Error columns: {[col for col in df_detailed.columns if 'Error' in col]}")
    
    print("\n" + "="*60)
    print("✅ All export tests passed!")
    print("="*60)

if __name__ == "__main__":
    test_export()