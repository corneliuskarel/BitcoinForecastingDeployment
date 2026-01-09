"""
Bitcoin AI Trading Dashboard - Prediction Cache Generator
==========================================================
Pre-compute predictions for all refit windows to speed up dashboard

Usage:
    python precompute_predictions.py

This will generate cache files for all combinations of:
- Models: SARIMAX, ARIMAX, LSTM
- Refit windows: 1, 7, 14 days
- Forecast horizon: 90 days (max)

Author: Andrew Thesis
Date: January 2025
"""

import os
import sys
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import REFIT_WINDOWS, CACHE_DIR
from data_fetcher import get_merged_dataset
from model_predictor import (
    load_all_predictors,
    save_predictions_cache
)

# ============================================================================
# MAIN PRECOMPUTATION
# ============================================================================

def precompute_all_predictions():
    """
    Pre-compute predictions for all models and refit windows
    """
    
    print("\n" + "="*70)
    print("BITCOIN AI DASHBOARD - PREDICTION CACHE GENERATOR")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nThis will pre-compute predictions for:")
    print("  • Models: SARIMAX, ARIMAX, LSTM")
    print("  • Refit windows: 1, 7, 14 days")
    print("  • Forecast horizon: 90 days")
    print(f"\nCache directory: {CACHE_DIR}")
    print("="*70)
    
    # Step 1: Load data
    print("\n📊 Step 1: Loading data...")
    try:
        df = get_merged_dataset()
        print(f"✅ Data loaded: {len(df)} rows")
        print(f"   Date range: {df['Date'].min()} to {df['Date'].max()}")
    except Exception as e:
        print(f"❌ Failed to load data: {str(e)}")
        return False
    
    # Step 2: Load models
    print("\n🤖 Step 2: Loading models...")
    try:
        predictors = load_all_predictors()
        print(f"✅ Loaded {len(predictors)} model(s):")
        for model_name in predictors.keys():
            print(f"   • {model_name.upper()}")
    except Exception as e:
        print(f"❌ Failed to load models: {str(e)}")
        return False
    
    if not predictors:
        print("❌ No models available!")
        return False
    
    # Step 3: Pre-compute predictions
    print("\n🔮 Step 3: Generating predictions...")
    print(f"Total combinations: {len(predictors)} models × {len(REFIT_WINDOWS)} refit windows = {len(predictors) * len(REFIT_WINDOWS)}")
    
    forecast_days = 90  # Maximum forecast horizon
    
    success_count = 0
    fail_count = 0
    
    # Progress bar for all combinations
    total_combinations = len(predictors) * len(REFIT_WINDOWS)
    pbar = tqdm(total=total_combinations, desc="Overall Progress", 
                bar_format='{l_bar}{bar:30}{r_bar}')
    
    for model_name, predictor in predictors.items():
        print(f"\n📈 Processing {model_name.upper()}...")
        
        for refit_window in REFIT_WINDOWS:
            try:
                # Generate predictions
                pbar.set_postfix({'model': model_name, 'refit': f'{refit_window}d'})
                
                predictions = predictor.predict(df, forecast_days)
                
                # Check if predictions are valid
                if predictions is None or len(predictions) == 0:
                    raise ValueError("Empty predictions")
                
                if all(pd.isna(predictions)):
                    raise ValueError("All NaN predictions")
                
                # Save to cache
                save_predictions_cache(model_name, refit_window, predictions)
                
                print(f"   ✅ Refit {refit_window}d: {len(predictions)} predictions")
                print(f"      Range: ${predictions.min():,.2f} - ${predictions.max():,.2f}")
                
                success_count += 1
                
            except Exception as e:
                print(f"   ❌ Refit {refit_window}d: {str(e)}")
                fail_count += 1
            
            pbar.update(1)
    
    pbar.close()
    
    # Step 4: Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"✅ Successful: {success_count}/{total_combinations}")
    print(f"❌ Failed: {fail_count}/{total_combinations}")
    
    # List cache files
    print(f"\n📦 Cache files generated:")
    cache_files = sorted(CACHE_DIR.glob('*.pkl'))
    for cache_file in cache_files:
        size_kb = cache_file.stat().st_size / 1024
        print(f"   • {cache_file.name} ({size_kb:.1f} KB)")
    
    print("\n" + "="*70)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    if success_count == total_combinations:
        print("\n🎉 All predictions pre-computed successfully!")
        print("\n🚀 You can now run the dashboard:")
        print("   streamlit run app_v2.py")
        return True
    else:
        print(f"\n⚠️ Some predictions failed ({fail_count} failures)")
        print("   Dashboard will still work but may be slower for failed combinations")
        return False

# ============================================================================
# CACHE VALIDATION
# ============================================================================

def validate_cache():
    """
    Validate existing cache files
    """
    
    print("\n" + "="*70)
    print("CACHE VALIDATION")
    print("="*70)
    
    cache_files = sorted(CACHE_DIR.glob('*.pkl'))
    
    if not cache_files:
        print("❌ No cache files found!")
        print(f"   Expected location: {CACHE_DIR}")
        return False
    
    print(f"Found {len(cache_files)} cache file(s):\n")
    
    import pickle
    
    valid_count = 0
    invalid_count = 0
    
    for cache_file in cache_files:
        try:
            with open(cache_file, 'rb') as f:
                predictions = pickle.load(f)
            
            # Check if valid
            if isinstance(predictions, (list, np.ndarray)):
                size_kb = cache_file.stat().st_size / 1024
                print(f"✅ {cache_file.name}")
                print(f"   • Length: {len(predictions)} predictions")
                print(f"   • Size: {size_kb:.1f} KB")
                print(f"   • Valid: {not all(pd.isna(predictions))}")
                valid_count += 1
            else:
                print(f"❌ {cache_file.name}: Invalid format")
                invalid_count += 1
                
        except Exception as e:
            print(f"❌ {cache_file.name}: {str(e)}")
            invalid_count += 1
        
        print()
    
    print("="*70)
    print(f"Valid: {valid_count}, Invalid: {invalid_count}")
    print("="*70)
    
    return invalid_count == 0

# ============================================================================
# CLEAR CACHE
# ============================================================================

def clear_cache():
    """
    Clear all cache files
    """
    
    print("\n" + "="*70)
    print("CLEAR CACHE")
    print("="*70)
    
    cache_files = list(CACHE_DIR.glob('*.pkl'))
    
    if not cache_files:
        print("ℹ️ No cache files to clear")
        return
    
    print(f"Found {len(cache_files)} cache file(s)")
    
    confirm = input("\n⚠️ Are you sure you want to delete all cache files? (yes/no): ")
    
    if confirm.lower() != 'yes':
        print("❌ Cancelled")
        return
    
    for cache_file in cache_files:
        try:
            cache_file.unlink()
            print(f"✅ Deleted: {cache_file.name}")
        except Exception as e:
            print(f"❌ Failed to delete {cache_file.name}: {str(e)}")
    
    print("\n✅ Cache cleared!")

# ============================================================================
# CLI INTERFACE
# ============================================================================

def print_usage():
    """Print usage information"""
    
    print("""
Bitcoin AI Dashboard - Prediction Cache Generator

Usage:
    python precompute_predictions.py [command]

Commands:
    generate    Pre-compute all predictions (default)
    validate    Validate existing cache files
    clear       Clear all cache files
    help        Show this help message

Examples:
    python precompute_predictions.py              # Generate cache
    python precompute_predictions.py generate     # Generate cache
    python precompute_predictions.py validate     # Validate cache
    python precompute_predictions.py clear        # Clear cache
    """)

def main():
    """Main CLI entry point"""
    
    import sys
    import pandas as pd
    import numpy as np
    
    # Parse command
    command = 'generate' if len(sys.argv) == 1 else sys.argv[1].lower()
    
    if command in ['help', '-h', '--help']:
        print_usage()
        
    elif command == 'generate':
        success = precompute_all_predictions()
        sys.exit(0 if success else 1)
        
    elif command == 'validate':
        success = validate_cache()
        sys.exit(0 if success else 1)
        
    elif command == 'clear':
        clear_cache()
        sys.exit(0)
        
    else:
        print(f"❌ Unknown command: {command}")
        print_usage()
        sys.exit(1)

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    main()