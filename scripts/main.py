"""
Main Pipeline Script
Orchestrates the complete fraud detection pipeline:
1. Data Ingestion
2. Data Processing
3. Model Training
4. Model Evaluation
5. Predictions
"""

import os
from src.fraud_detection.data import load_train_data, load_test_data
from src.fraud_detection.features import prepare_train_test
from src.fraud_detection.models import train_fraud_model, evaluate_model, get_feature_importance
from src.fraud_detection.prediction import predict_fraud


def main():
    """
    Main pipeline execution
    """
    print("="*70)
    print("CREDIT CARD FRAUD DETECTION PIPELINE")
    print("="*70)
    
    # Step 1: Data Ingestion
    print("\n[STEP 1] DATA INGESTION")
    print("-"*70)
    train_df = load_train_data('data/fraudTrain.csv')
    test_df = load_test_data('data/fraudTest.csv')
    
    # Step 2: Data Processing
    print("\n[STEP 2] DATA PROCESSING & FEATURE ENGINEERING")
    print("-"*70)
    X_train, y_train, X_test, y_test, feature_cols, label_encoders = prepare_train_test(
        train_df, test_df
    )
    
    # Step 3: Model Training
    print("\n[STEP 3] MODEL TRAINING")
    print("-"*70)
    model = train_fraud_model(X_train, y_train, 'models/fraud_model.joblib')
    
    # Step 4: Model Evaluation
    print("\n[STEP 4] MODEL EVALUATION")
    print("-"*70)
    metrics = evaluate_model(model, X_test, y_test)
    
    # Step 5: Feature Importance
    print("\n[STEP 5] FEATURE IMPORTANCE ANALYSIS")
    print("-"*70)
    get_feature_importance(model, feature_cols, top_n=20)
    
    # Step 6: Sample Predictions
    print("\n[STEP 6] SAMPLE PREDICTIONS")
    print("-"*70)
    sample_df = test_df.head(100)
    predictions = predict_fraud(sample_df, 'models/fraud_model.joblib')
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nModel saved at: models/fraud_model.joblib")
    print(f"Test ROC AUC: {metrics['roc_auc']:.4f}")
    print("\nYou can now use the model to make predictions on new data!")


if __name__ == "__main__":
    main()

