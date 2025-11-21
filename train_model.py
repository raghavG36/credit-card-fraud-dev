"""
Model Training Module
Trains a fraud detection model using processed features
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import os


def train_fraud_model(X_train, y_train, model_path='models/fraud_model.joblib'):
    """
    Train a Random Forest classifier for fraud detection
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_path: Path to save the trained model
        
    Returns:
        Trained model
    """
    print("\nTraining fraud detection model...")
    print(f"Training samples: {len(X_train)}")
    print(f"Fraud cases: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.2f}%)")
    
    # Use Random Forest (good for imbalanced data and interpretability)
    # Using class_weight='balanced' to handle imbalanced classes
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    print("Fitting model...")
    model.fit(X_train, y_train)
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    # Save model
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    print("Model saved successfully!")
    
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance on test set
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        
    Returns:
        dict: Evaluation metrics
    """
    print("\nEvaluating model on test set...")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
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
    print(f"\nTrue Negatives: {cm[0,0]}")
    print(f"False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}")
    print(f"True Positives: {cm[1,1]}")
    
    # ROC AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    metrics = {
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    return metrics


def get_feature_importance(model, feature_names, top_n=20):
    """
    Get and display feature importance
    
    Args:
        model: Trained Random Forest model
        feature_names: List of feature names
        top_n: Number of top features to display
    """
    print("\n" + "="*50)
    print(f"TOP {top_n} FEATURE IMPORTANCES")
    print("="*50)
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    for i, idx in enumerate(indices, 1):
        print(f"{i:2d}. {feature_names[idx]:30s} {importances[idx]:.6f}")

