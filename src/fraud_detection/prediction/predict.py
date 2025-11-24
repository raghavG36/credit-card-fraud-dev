"""
Prediction Module
Loads trained model and makes predictions on new data
"""

import pandas as pd
import numpy as np
import joblib
import os
from ..features.process_data import process_features


def load_model(model_path='models/fraud_model.joblib'):
    """
    Load trained model from disk
    
    Args:
        model_path: Path to saved model
        
    Returns:
        Trained model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    print("Model loaded successfully!")
    
    return model


def predict_fraud(df, model_path='models/fraud_model.joblib', threshold=0.5):
    """
    Make fraud predictions on new transaction data
    
    Args:
        df: DataFrame with transaction data (same format as training data)
        model_path: Path to trained model
        threshold: Probability threshold for fraud classification
        
    Returns:
        DataFrame: Original DataFrame with added 'fraud_probability' and 'is_fraud_pred' columns
    """
    # Load model
    model = load_model(model_path)
    
    # Get expected feature names from the model (sklearn stores these)
    # For sklearn >= 1.0, use feature_names_in_
    if hasattr(model, 'feature_names_in_'):
        expected_feature_names = list(model.feature_names_in_)
    else:
        # Fallback: try to get from training data if available
        # Or process features and hope they match
        expected_feature_names = None
    
    # Process features (same as training)
    print("Processing features for prediction...")
    df_processed, feature_cols, _ = process_features(df)
    
    # If we have expected feature names from the model, use those
    if expected_feature_names is not None:
        # Ensure all expected features exist (add missing ones with 0)
        for col in expected_feature_names:
            if col not in df_processed.columns:
                df_processed[col] = 0
        # Use expected feature names in the correct order
        feature_cols = expected_feature_names
    else:
        # Fallback: ensure all processed features exist
        for col in feature_cols:
            if col not in df_processed.columns:
                df_processed[col] = 0
    
    # Extract features in the correct order
    X = df_processed[feature_cols].fillna(0)
    
    # Make predictions
    print("Making predictions...")
    fraud_probabilities = model.predict_proba(X)[:, 1]
    fraud_predictions = (fraud_probabilities >= threshold).astype(int)
    
    # Add predictions to original dataframe
    df_result = df.copy()
    df_result['fraud_probability'] = fraud_probabilities
    df_result['is_fraud_pred'] = fraud_predictions
    
    print(f"\nPredictions complete!")
    print(f"Total transactions: {len(df_result)}")
    print(f"Predicted fraud cases: {fraud_predictions.sum()} ({fraud_predictions.sum()/len(df_result)*100:.2f}%)")
    
    return df_result


if __name__ == "__main__":
    # Example usage
    from ..data.load_data import load_test_data
    
    # Load test data
    test_df = load_test_data()
    
    # Make predictions on a sample
    sample_df = test_df.head(1000)
    predictions = predict_fraud(sample_df)
    
    print("\nSample predictions:")
    print(predictions[['trans_date_trans_time', 'amt', 'fraud_probability', 'is_fraud_pred']].head(10))

