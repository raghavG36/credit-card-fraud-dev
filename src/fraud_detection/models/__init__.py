"""
Model Training Module
"""

from .train_model import (
    train_fraud_model,
    evaluate_model,
    get_feature_importance
)

# MLOps functions are imported directly from train_model_mlops when needed
# to avoid circular dependencies

__all__ = [
    'train_fraud_model',
    'evaluate_model',
    'get_feature_importance'
]

