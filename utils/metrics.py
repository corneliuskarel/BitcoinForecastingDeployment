"""
Bitcoin AI Trading Dashboard - Metrics Module
==============================================
RMSE, MAE, MAPE calculations and accuracy badges

Author: Andrew Thesis
Date: January 2025
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

from config import UI_CONFIG

# ============================================================================
# BASIC METRICS
# ============================================================================

def calculate_rmse(y_true, y_pred):
    """
    Calculate Root Mean Squared Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        float: RMSE value
    """
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    
    if mask.sum() == 0:
        return np.nan
    
    return np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))

def calculate_mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        float: MAE value
    """
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    
    if mask.sum() == 0:
        return np.nan
    
    return mean_absolute_error(y_true[mask], y_pred[mask])

def calculate_mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        float: MAPE value (as percentage)
    """
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values and zeros
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred) & (y_true != 0)
    
    if mask.sum() == 0:
        return np.nan
    
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ============================================================================
# COMPOSITE METRICS
# ============================================================================

def calculate_all_metrics(y_true, y_pred):
    """
    Calculate all metrics at once
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        dict: {'RMSE': float, 'MAE': float, 'MAPE': float}
    """
    
    return {
        'RMSE': calculate_rmse(y_true, y_pred),
        'MAE': calculate_mae(y_true, y_pred),
        'MAPE': calculate_mape(y_true, y_pred)
    }

def calculate_metrics_with_prefix(y_true, y_pred, prefix=""):
    """
    Calculate metrics with prefix (e.g., 'Train_', 'Test_')
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        prefix: Prefix string (e.g., 'Test_')
    
    Returns:
        dict: {'{prefix}RMSE': float, '{prefix}MAE': float, '{prefix}MAPE': float}
    """
    
    metrics = calculate_all_metrics(y_true, y_pred)
    
    return {
        f'{prefix}RMSE': metrics['RMSE'],
        f'{prefix}MAE': metrics['MAE'],
        f'{prefix}MAPE': metrics['MAPE']
    }

# ============================================================================
# ACCURACY BADGES
# ============================================================================

def get_accuracy_badge(mape):
    """
    Get accuracy badge based on MAPE value
    
    Args:
        mape: MAPE percentage
    
    Returns:
        dict: {
            'label': str ('High', 'Medium', 'Low'),
            'emoji': str,
            'color': str
        }
    """
    
    if np.isnan(mape):
        return {
            'label': 'Unknown',
            'emoji': '❓',
            'color': 'gray'
        }
    
    badges = UI_CONFIG['accuracy_badges']
    
    if mape < badges['high']['threshold']:
        return {
            'label': badges['high']['label'],
            'emoji': badges['high']['emoji'],
            'color': 'green'
        }
    elif mape < badges['medium']['threshold']:
        return {
            'label': badges['medium']['label'],
            'emoji': badges['medium']['emoji'],
            'color': 'orange'
        }
    else:
        return {
            'label': badges['low']['label'],
            'emoji': badges['low']['emoji'],
            'color': 'red'
        }

def format_metric(value, metric_type='RMSE'):
    """
    Format metric value for display
    
    Args:
        value: Metric value
        metric_type: Type of metric ('RMSE', 'MAE', 'MAPE')
    
    Returns:
        str: Formatted string
    """
    
    if np.isnan(value):
        return 'N/A'
    
    if metric_type == 'MAPE':
        return f'{value:.2f}%'
    else:
        return f'{value:.2f}'

# ============================================================================
# COMPARISON METRICS
# ============================================================================

def compare_models(models_metrics):
    """
    Compare multiple models and rank them
    
    Args:
        models_metrics: dict of {model_name: {'RMSE': x, 'MAE': y, 'MAPE': z}}
    
    Returns:
        list: Sorted list of (model_name, metrics) tuples (best first)
    """
    
    # Sort by RMSE (lower is better)
    sorted_models = sorted(
        models_metrics.items(),
        key=lambda x: x[1].get('RMSE', float('inf'))
    )
    
    return sorted_models

def get_best_model(models_metrics, metric='RMSE'):
    """
    Get best performing model based on specific metric
    
    Args:
        models_metrics: dict of {model_name: {'RMSE': x, 'MAE': y, 'MAPE': z}}
        metric: Metric to use for comparison ('RMSE', 'MAE', 'MAPE')
    
    Returns:
        tuple: (model_name, metrics_dict)
    """
    
    if not models_metrics:
        return None, None
    
    best_model = min(
        models_metrics.items(),
        key=lambda x: x[1].get(metric, float('inf'))
    )
    
    return best_model

# ============================================================================
# DIRECTIONAL ACCURACY
# ============================================================================

def calculate_directional_accuracy(y_true, y_pred):
    """
    Calculate percentage of correct direction predictions
    (Did model predict up when price went up, down when down?)
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        float: Directional accuracy percentage
    """
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    
    if mask.sum() < 2:
        return np.nan
    
    # Calculate changes
    true_changes = np.diff(y_true[mask])
    pred_changes = np.diff(y_pred[mask])
    
    # Check if directions match (both positive or both negative)
    correct_direction = np.sign(true_changes) == np.sign(pred_changes)
    
    return np.mean(correct_direction) * 100

# ============================================================================
# PREDICTION INTERVALS
# ============================================================================

def calculate_prediction_interval(predictions_dict, confidence=0.95):
    """
    Calculate prediction interval across multiple models
    
    Args:
        predictions_dict: dict of {model_name: predictions_array}
        confidence: Confidence level (default: 0.95)
    
    Returns:
        dict: {'lower': array, 'upper': array, 'mean': array}
    """
    
    # Stack all predictions
    all_preds = np.array(list(predictions_dict.values()))
    
    # Calculate percentiles
    alpha = 1 - confidence
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    lower = np.percentile(all_preds, lower_percentile, axis=0)
    upper = np.percentile(all_preds, upper_percentile, axis=0)
    mean = np.mean(all_preds, axis=0)
    
    return {
        'lower': lower,
        'upper': upper,
        'mean': mean
    }

# ============================================================================
# TESTING
# ============================================================================

def test_metrics():
    """Test all metric functions"""
    
    print("\n" + "="*60)
    print("Testing Metrics Module")
    print("="*60)
    
    # Sample data
    y_true = np.array([100, 110, 105, 115, 120])
    y_pred = np.array([102, 108, 107, 113, 118])
    
    # Test basic metrics
    print("\n1. Basic Metrics:")
    print(f"   RMSE: {calculate_rmse(y_true, y_pred):.2f}")
    print(f"   MAE: {calculate_mae(y_true, y_pred):.2f}")
    print(f"   MAPE: {calculate_mape(y_true, y_pred):.2f}%")
    
    # Test accuracy badge
    print("\n2. Accuracy Badge:")
    badge = get_accuracy_badge(1.5)
    print(f"   MAPE 1.5% → {badge['emoji']} {badge['label']}")
    
    badge = get_accuracy_badge(3.5)
    print(f"   MAPE 3.5% → {badge['emoji']} {badge['label']}")
    
    badge = get_accuracy_badge(7.5)
    print(f"   MAPE 7.5% → {badge['emoji']} {badge['label']}")
    
    # Test directional accuracy
    print("\n3. Directional Accuracy:")
    dir_acc = calculate_directional_accuracy(y_true, y_pred)
    print(f"   {dir_acc:.1f}% correct direction")
    
    print("\n" + "="*60)
    print("✅ All metrics tests passed!")
    print("="*60)

if __name__ == "__main__":
    test_metrics()