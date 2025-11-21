"""
Test script to verify model can successfully predict on test data
"""

import pandas as pd
from load_data import load_test_data
from predict import predict_fraud
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import os


def test_model_predictions():
    """
    Test the model's ability to predict on test data
    """
    print("="*70)
    print("TESTING MODEL PREDICTIONS ON TEST DATA")
    print("="*70)
    
    # Check if model exists
    model_path = 'models/fraud_model.joblib'
    if not os.path.exists(model_path):
        print(f"\n[ERROR] Model not found at {model_path}")
        print("Please train the model first using: python main.py")
        return False
    
    print(f"\n[OK] Model found at {model_path}")
    
    # Load test data
    print("\n" + "-"*70)
    print("Loading test data...")
    print("-"*70)
    try:
        test_df = load_test_data('data/fraudTest.csv')
        print(f"[OK] Loaded {len(test_df):,} test samples")
    except Exception as e:
        print(f"[ERROR] Loading test data: {e}")
        return False
    
    # Use a larger sample for testing (first 5000 rows to ensure we have fraud cases)
    print("\n" + "-"*70)
    print("Testing predictions on sample (5000 transactions)...")
    print("-"*70)
    sample_df = test_df.head(5000).copy()
    
    # Check if we have fraud cases in the sample
    if 'is_fraud' in sample_df.columns:
        fraud_count = sample_df['is_fraud'].sum()
        print(f"Sample contains {fraud_count} actual fraud cases out of {len(sample_df)} transactions")
    
    try:
        # Make predictions
        predictions = predict_fraud(sample_df, model_path, threshold=0.5)
        print("\n[OK] Predictions completed successfully!")
        
        # Display sample results
        print("\n" + "="*70)
        print("SAMPLE PREDICTIONS")
        print("="*70)
        display_cols = ['trans_date_trans_time', 'amt', 'category', 'fraud_probability', 'is_fraud_pred']
        if 'is_fraud' in predictions.columns:
            display_cols.append('is_fraud')
        
        print(predictions[display_cols].head(10).to_string())
        
        # If we have actual labels, calculate metrics
        if 'is_fraud' in predictions.columns:
            print("\n" + "="*70)
            print("PREDICTION METRICS")
            print("="*70)
            
            y_true = predictions['is_fraud']
            y_pred = predictions['is_fraud_pred']
            y_proba = predictions['fraud_probability']
            
            # Accuracy
            accuracy = accuracy_score(y_true, y_pred)
            print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            
            # ROC AUC (only if we have both classes)
            if len(y_true.unique()) > 1:
                roc_auc = roc_auc_score(y_true, y_proba)
                print(f"ROC AUC: {roc_auc:.4f}")
            else:
                print(f"ROC AUC: Cannot calculate (only one class present in sample)")
            
            # Confusion Matrix
            cm = confusion_matrix(y_true, y_pred)
            print(f"\nConfusion Matrix:")
            print(f"  True Negatives (Legitimate):  {cm[0,0]}")
            print(f"  False Positives (False Alarms): {cm[0,1]}")
            print(f"  False Negatives (Missed Fraud): {cm[1,0]}")
            print(f"  True Positives (Caught Fraud):  {cm[1,1]}")
            
            # Classification Report
            print(f"\nClassification Report:")
            print(classification_report(y_true, y_pred, target_names=['Legitimate', 'Fraud']))
            
            # Fraud detection summary
            actual_fraud = y_true.sum()
            predicted_fraud = y_pred.sum()
            caught_fraud = ((y_true == 1) & (y_pred == 1)).sum()
            
            print(f"\n" + "="*70)
            print("FRAUD DETECTION SUMMARY")
            print("="*70)
            print(f"Actual fraud cases:      {actual_fraud}")
            print(f"Predicted fraud cases:   {predicted_fraud}")
            print(f"Fraud cases caught:      {caught_fraud}")
            if actual_fraud > 0:
                print(f"Detection rate:          {caught_fraud/actual_fraud*100:.2f}%")
        
        print("\n" + "="*70)
        print("[SUCCESS] TEST PASSED: Model successfully predicts on test data!")
        print("="*70)
        return True
        
    except Exception as e:
        print(f"\n[ERROR] During prediction: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_model_predictions()
    if not success:
        exit(1)

