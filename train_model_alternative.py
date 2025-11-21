"""
Alternative Model Training Module
Uses open-source libraries and algorithms for fraud detection
Includes options for Isolation Forest, AutoML, and other pre-built solutions
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import os


def train_isolation_forest(X_train, y_train, model_path='models/isolation_forest_model.joblib', contamination=0.01):
    """
    Train Isolation Forest - an unsupervised anomaly detection algorithm
    Good for fraud detection as it doesn't require labeled data during training
    
    Args:
        X_train: Training features
        y_train: Training labels (optional, for evaluation)
        model_path: Path to save the model
        contamination: Expected proportion of outliers (fraud cases)
        
    Returns:
        Trained Isolation Forest model
    """
    print("\nTraining Isolation Forest (Unsupervised Anomaly Detection)...")
    print(f"Training samples: {len(X_train)}")
    
    # Isolation Forest is unsupervised - it doesn't need labels
    # But we can use labels for evaluation
    model = IsolationForest(
        contamination=contamination,  # Expected fraud rate
        random_state=42,
        n_estimators=100,
        n_jobs=-1,
        verbose=1
    )
    
    print("Fitting model...")
    model.fit(X_train)
    
    # Save model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    print("Model saved successfully!")
    
    return model


def train_with_pycaret(X_train, y_train, model_path='models/pycaret_model.joblib'):
    """
    Train using PyCaret - AutoML library that automatically selects best model
    
    Note: Requires: pip install pycaret
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_path: Path to save the model
        
    Returns:
        Best model from PyCaret
    """
    try:
        from pycaret.classification import setup, compare_models, finalize_model, save_model
        
        print("\nTraining with PyCaret AutoML...")
        
        # Combine features and target
        train_data = X_train.copy()
        train_data['is_fraud'] = y_train
        
        # Setup PyCaret
        clf = setup(
            data=train_data,
            target='is_fraud',
            session_id=42,
            silent=True,
            verbose=False
        )
        
        # Compare and select best model
        print("Comparing models...")
        best_model = compare_models(sort='AUC', verbose=False)
        
        # Finalize model
        final_model = finalize_model(best_model)
        
        # Save model
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        save_model(final_model, model_path.replace('.joblib', ''))
        
        print(f"Best model saved to {model_path}")
        return final_model
        
    except ImportError:
        print("PyCaret not installed. Install with: pip install pycaret")
        return None


def train_with_lightgbm(X_train, y_train, model_path='models/lightgbm_model.joblib'):
    """
    Train using LightGBM - Fast and efficient gradient boosting
    
    Note: Requires: pip install lightgbm
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_path: Path to save the model
        
    Returns:
        Trained LightGBM model
    """
    try:
        import lightgbm as lgb
        
        print("\nTraining with LightGBM...")
        print(f"Training samples: {len(X_train)}")
        print(f"Fraud cases: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.2f}%)")
        
        # Create LightGBM dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # Parameters optimized for fraud detection
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': 0,
            'is_unbalance': True,  # Handle imbalanced data
            'scale_pos_weight': len(y_train[y_train == 0]) / len(y_train[y_train == 1])
        }
        
        # Train model
        model = lgb.train(
            params,
            train_data,
            num_boost_round=100,
            valid_sets=[train_data],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(10)]
        )
        
        # Save model
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        print(f"\nSaving model to {model_path}...")
        joblib.dump(model, model_path)
        print("Model saved successfully!")
        
        return model
        
    except ImportError:
        print("LightGBM not installed. Install with: pip install lightgbm")
        return None


def train_with_xgboost(X_train, y_train, model_path='models/xgboost_model.joblib'):
    """
    Train using XGBoost - Popular gradient boosting library
    
    Note: Requires: pip install xgboost
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_path: Path to save the model
        
    Returns:
        Trained XGBoost model
    """
    try:
        import xgboost as xgb
        
        print("\nTraining with XGBoost...")
        print(f"Training samples: {len(X_train)}")
        print(f"Fraud cases: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.2f}%)")
        
        # Create XGBoost DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train)
        
        # Parameters optimized for fraud detection
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': len(y_train[y_train == 0]) / len(y_train[y_train == 1]),
            'random_state': 42
        }
        
        # Train model
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=100,
            evals=[(dtrain, 'train')],
            verbose_eval=10
        )
        
        # Save model
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        print(f"\nSaving model to {model_path}...")
        joblib.dump(model, model_path)
        print("Model saved successfully!")
        
        return model
        
    except ImportError:
        print("XGBoost not installed. Install with: pip install xgboost")
        return None


def evaluate_isolation_forest(model, X_test, y_test):
    """
    Evaluate Isolation Forest model
    Note: Isolation Forest returns -1 for anomalies, 1 for normal
    """
    print("\nEvaluating Isolation Forest on test set...")
    
    # Predictions: -1 = anomaly (fraud), 1 = normal
    predictions = model.predict(X_test)
    
    # Convert to binary: -1 -> 1 (fraud), 1 -> 0 (normal)
    y_pred = (predictions == -1).astype(int)
    
    # Metrics
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    print("\n" + "="*50)
    print("CONFUSION MATRIX")
    print("="*50)
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Get anomaly scores (lower = more anomalous)
    scores = model.score_samples(X_test)
    # Convert scores to probabilities (normalize)
    scores_normalized = (scores - scores.min()) / (scores.max() - scores.min())
    fraud_probabilities = 1 - scores_normalized  # Invert so higher = more fraud
    
    roc_auc = roc_auc_score(y_test, fraud_probabilities)
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    return {
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'fraud_probabilities': fraud_probabilities
    }


if __name__ == "__main__":
    # Example usage
    from load_data import load_train_data, load_test_data
    from process_data import prepare_train_test
    
    print("Loading data...")
    train_df = load_train_data()
    test_df = load_test_data()
    
    print("Processing features...")
    X_train, y_train, X_test, y_test, feature_cols, _ = prepare_train_test(train_df, test_df)
    
    # Option 1: Isolation Forest (unsupervised, no labels needed)
    print("\n" + "="*70)
    print("OPTION 1: ISOLATION FOREST")
    print("="*70)
    iso_model = train_isolation_forest(X_train, y_train)
    evaluate_isolation_forest(iso_model, X_test, y_test)
    
    # Option 2: LightGBM (if installed)
    # print("\n" + "="*70)
    # print("OPTION 2: LIGHTGBM")
    # print("="*70)
    # lgb_model = train_with_lightgbm(X_train, y_train)
    
    # Option 3: XGBoost (if installed)
    # print("\n" + "="*70)
    # print("OPTION 3: XGBOOST")
    # print("="*70)
    # xgb_model = train_with_xgboost(X_train, y_train)

