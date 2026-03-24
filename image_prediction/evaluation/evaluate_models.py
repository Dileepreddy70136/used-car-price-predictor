"""
evaluate_models.py — Comprehensive Model Evaluation
=====================================================
Runs both CNN and Random Forest evaluation, generates reports,
and prints a formatted summary of all metrics.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

# ─── Add parent directory to path ────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import METADATA_PATH, CNN_MODEL_PATH, EVAL_DIR


def print_evaluation_report():
    """
    Print a comprehensive evaluation report for all models.
    
    Reads saved metadata and displays formatted metrics for:
    - Random Forest Regressor (MAE, RMSE, R2)
    - CNN Condition Classifier (accuracy, if available)
    """
    print("\n" + "=" * 60)
    print("  MODEL EVALUATION REPORT")
    print("=" * 60)
    
    # ─── Random Forest Metrics ───────────────────────────────────
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)
        
        print("\n  [1] RANDOM FOREST REGRESSOR")
        print("  " + "-" * 45)
        print(f"  Model Type : {metadata.get('model_type', 'N/A')}")
        print(f"  R2 Score   : {metadata.get('rf_r2', 0):.4f} ({metadata.get('rf_r2', 0)*100:.1f}%)")
        print(f"  MAE        : Rs.{metadata.get('rf_mae', 0):,.0f}")
        print(f"  RMSE       : Rs.{metadata.get('rf_rmse', 0):,.0f}")
        print(f"  Features   : {metadata.get('features', [])}")
        
        if metadata.get("best_params"):
            print(f"  Best Params: {metadata['best_params']}")
    else:
        print("\n  [!] Random Forest metadata not found.")
        print("      Run: python models/train_price_model.py")
    
    # ─── CNN Metrics ─────────────────────────────────────────────
    print(f"\n  [2] CNN CONDITION CLASSIFIER (MobileNetV2)")
    print("  " + "-" * 45)
    
    if os.path.exists(CNN_MODEL_PATH):
        print(f"  Model File : {CNN_MODEL_PATH}")
        print(f"  Status     : Trained and saved")
        
        # Check for training history plot
        cnn_plot = os.path.join(EVAL_DIR, "cnn_training_history.png")
        if os.path.exists(cnn_plot):
            print(f"  History Plot: {cnn_plot}")
    else:
        print("  Status     : NOT TRAINED")
        print("  To train   : python models/train_cnn.py")
        print("  Note       : Requires TensorFlow >= 2.10")
    
    # ─── Available Plots ─────────────────────────────────────────
    print(f"\n  [3] EVALUATION PLOTS")
    print("  " + "-" * 45)
    
    if os.path.exists(EVAL_DIR):
        plots = [f for f in os.listdir(EVAL_DIR) if f.endswith(".png")]
        for plot in sorted(plots):
            print(f"   - {plot}")
        print(f"\n  Total plots: {len(plots)}")
    else:
        print("  No plots found.")
    
    print("\n" + "=" * 60)
    print("  REPORT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    print_evaluation_report()
