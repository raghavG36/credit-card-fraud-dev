"""
Main Pipeline Script with MLOps Integration
Orchestrates the complete fraud detection pipeline with MLOps
"""

import os
from src.fraud_detection.data import load_train_data, load_test_data
from src.fraud_detection.features import prepare_train_test
from src.fraud_detection.models.train_model_mlops import train_fraud_model_mlops, evaluate_model_mlops, get_feature_importance_mlops
from mlops.model_registry import get_model_registry
from config.load_config import get_config


def main():
    """
    Main pipeline execution with MLOps
    """
    print("="*70)
    print("CREDIT CARD FRAUD DETECTION PIPELINE (WITH MLOPS)")
    print("="*70)
    
    # Load configuration
    config = get_config("training_config")
    
    # Step 1: Data Ingestion
    print("\n[STEP 1] DATA INGESTION")
    print("-"*70)
    train_df = load_train_data(config["data"]["train_path"])
    test_df = load_test_data(config["data"]["test_path"])
    
    # Step 2: Data Processing
    print("\n[STEP 2] DATA PROCESSING & FEATURE ENGINEERING")
    print("-"*70)
    X_train, y_train, X_test, y_test, feature_cols, label_encoders = prepare_train_test(
        train_df, test_df
    )
    
    # Step 3: Model Training (with MLOps)
    print("\n[STEP 3] MODEL TRAINING (WITH MLOPS)")
    print("-"*70)
    model, metrics, version = train_fraud_model_mlops(
        X_train, y_train, X_test, y_test
    )
    
    # Step 4: Model Evaluation
    print("\n[STEP 4] MODEL EVALUATION")
    print("-"*70)
    detailed_metrics = evaluate_model_mlops(model, X_test, y_test, feature_cols)
    
    # Step 5: Feature Importance
    print("\n[STEP 5] FEATURE IMPORTANCE ANALYSIS")
    print("-"*70)
    get_feature_importance_mlops(model, feature_cols, top_n=20)
    
    # Step 6: Model Registry Info
    print("\n[STEP 6] MODEL REGISTRY")
    print("-"*70)
    registry = get_model_registry()
    model_info = registry.get_model_info(version)
    print(f"Model Version: v{version}")
    print(f"Status: {model_info.get('status', 'unknown')}")
    print(f"Created: {model_info.get('created_at', 'unknown')}")
    print(f"ROC AUC: {metrics.get('roc_auc', 0):.4f}")
    
    # Ask if should promote to production
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nModel saved at: {model_info.get('model_path', 'unknown')}")
    print(f"Model version: v{version}")
    print(f"Test ROC AUC: {metrics.get('roc_auc', 0):.4f}")
    print(f"\nTo promote this model to production, run:")
    print(f"  from mlops.model_registry import get_model_registry")
    print(f"  registry = get_model_registry()")
    print(f"  registry.promote_to_production('{version}')")
    print("\nTo view MLflow experiments, run:")
    print(f"  mlflow ui")
    print("\nYou can now use the model to make predictions on new data!")


if __name__ == "__main__":
    main()

