"""
Bitcoin AI Trading Dashboard - Utils Package
=============================================
Utility modules for the dashboard

Author: Andrew Thesis
Date: January 2025
"""

# Version
__version__ = '2.0.0'

# Import commonly used functions for convenience
from .metrics import (
    calculate_rmse,
    calculate_mae,
    calculate_mape,
    calculate_all_metrics,
    get_accuracy_badge,
    format_metric
)

from .alerts import (
    check_price_alert,
    should_show_alert,
    display_alert,
    generate_alert_message,
    AlertHistory
)

from .export import (
    prepare_export_dataframe,
    quick_export_csv,
    quick_export_excel,
    create_download_button
)

__all__ = [
    # Metrics
    'calculate_rmse',
    'calculate_mae',
    'calculate_mape',
    'calculate_all_metrics',
    'get_accuracy_badge',
    'format_metric',
    
    # Alerts
    'check_price_alert',
    'should_show_alert',
    'display_alert',
    'generate_alert_message',
    'AlertHistory',
    
    # Export
    'prepare_export_dataframe',
    'quick_export_csv',
    'quick_export_excel',
    'create_download_button'
]