"""
Model Training Module with MLOps Integration
Trains fraud detection model with experiment tracking and versioning
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import joblib
import os
from datetime import datetime

# MLOps imports
from mlops.model_registry import get_model_registry
from mlops.mlflow_tracking import get_mlflow_tracker
from config.load_config import get_config


def train_fraud_model_mlops(
    X_train, 
    y_train, 
    X_test=None,
    y_test=None,
    config_name: str = "training_config"
):
    """
    Train a Random Forest classifier with MLOps integration
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features (optional, for evaluation)
        y_test: Test labels (optional, for evaluation)
        config_name: Configuration file name
        
    Returns:
        Trained model and metrics
    """
    # Load configuration
    config = get_config(config_name)
    model_config = config.get("model", {})
    params = model_config.get("parameters", {})
    
    print("\n" + "="*70)
    print("TRAINING FRAUD DETECTION MODEL (WITH MLOPS)")
    print("="*70)
    print(f"Training samples: {len(X_train):,}")
    print(f"Fraud cases: {y_train.sum():,} ({y_train.sum()/len(y_train)*100:.2f}%)")
    
    # Initialize MLOps components
    mlflow_tracker = get_mlflow_tracker(
        experiment_name=config.get("mlflow", {}).get("experiment_name", "fraud-detection")
    )
    model_registry = get_model_registry(
        registry_path=config.get("paths", {}).get("registry_path", "mlops/registry")
    )
    
    # Start MLflow run
    run_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    mlflow_tracker.start_run(run_name=run_name)
    
    try:
        # Log parameters
        mlflow_tracker.log_params(params)
        mlflow_tracker.log_param("training_samples", len(X_train))
        mlflow_tracker.log_param("fraud_rate", float(y_train.sum() / len(y_train)))
        
        # Create and train model
        print("\nCreating model...")
        model = RandomForestClassifier(**params)
        
        print("Training model...")
        model.fit(X_train, y_train)
        
        # Evaluate model
        metrics = {}
        if X_test is not None and y_test is not None:
            print("\nEvaluating model...")
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = {
                "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0))
            }
            
            # Log metrics to MLflow
            mlflow_tracker.log_metrics(metrics)
            
            # Print metrics
            print("\n" + "="*70)
            print("MODEL PERFORMANCE METRICS")
            print("="*70)
            for metric_name, metric_value in metrics.items():
                print(f"{metric_name.upper()}: {metric_value:.4f}")
        
        # Get feature importance
        feature_importances = model.feature_importances_
        feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(len(feature_importances))]
        
        # Log feature importance
        mlflow_tracker.log_feature_importance(feature_names, feature_importances.tolist())
        
        # Log model to MLflow
        mlflow_tracker.log_model(model, "model")
        
        # Register model in registry
        hyperparameters = params.copy()
        version = model_registry.register_model(
            model=model,
            metrics=metrics,
            hyperparameters=hyperparameters,
            feature_names=feature_names,
            training_data_info={
                "n_samples": len(X_train),
                "n_features": len(feature_names),
                "fraud_rate": float(y_train.sum() / len(y_train))
            }
        )
        
        mlflow_tracker.log_param("model_version", version)
        
        print(f"\n✅ Model training completed!")
        print(f"✅ Model version: v{version}")
        print(f"✅ Registered in model registry")
        print(f"✅ Logged to MLflow experiment: {mlflow_tracker.experiment_name}")
        
        return model, metrics, version
        
    finally:
        # End MLflow run
        mlflow_tracker.end_run()


def evaluate_model_mlops(model, X_test, y_test, feature_names=None):
    """
    Evaluate model and return comprehensive metrics
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        feature_names: List of feature names
        
    Returns:
        Dictionary of metrics
    """
    print("\nEvaluating model on test set...")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0))
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['true_negatives'] = int(cm[0, 0])
    metrics['false_positives'] = int(cm[0, 1])
    metrics['false_negatives'] = int(cm[1, 0])
    metrics['true_positives'] = int(cm[1, 1])
    
    # Print report
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    print("\n" + "="*50)
    print("CONFUSION MATRIX")
    print("="*50)
    print(cm)
    print(f"\nTrue Negatives: {cm[0,0]}")
    print(f"False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}")
    print(f"True Positives: {cm[1,1]}")
    
    print(f"\nROC AUC Score: {metrics['roc_auc']:.4f}")
    
    return metrics


def get_feature_importance_mlops(model, feature_names, top_n=20):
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

