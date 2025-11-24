"""
MLflow Tracking Module
Integrates MLflow for experiment tracking and model registry
"""

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import os
from typing import Dict, Optional
from pathlib import Path


class MLflowTracker:
    """
    MLflow experiment tracking wrapper
    """
    
    def __init__(
        self,
        experiment_name: str = "fraud-detection",
        tracking_uri: Optional[str] = None
    ):
        """
        Initialize MLflow tracker
        
        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking URI (default: local ./mlruns)
        """
        # Set tracking URI (default to local)
        if tracking_uri is None:
            tracking_uri = "file://" + str(Path.cwd() / "mlruns")
        
        mlflow.set_tracking_uri(tracking_uri)
        
        # Set or create experiment
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(experiment_name)
            else:
                experiment_id = experiment.experiment_id
        except Exception:
            experiment_id = mlflow.create_experiment(experiment_name)
        
        mlflow.set_experiment(experiment_name)
        
        self.experiment_name = experiment_name
        self.client = MlflowClient()
        self.current_run = None
    
    def start_run(self, run_name: Optional[str] = None):
        """Start a new MLflow run"""
        self.current_run = mlflow.start_run(run_name=run_name)
        return self.current_run
    
    def end_run(self):
        """End current MLflow run"""
        if self.current_run:
            mlflow.end_run()
            self.current_run = None
    
    def log_params(self, params: Dict):
        """
        Log hyperparameters
        
        Args:
            params: Dictionary of parameters
        """
        mlflow.log_params(params)
    
    def log_param(self, key: str, value):
        """
        Log a single parameter
        
        Args:
            key: Parameter name
            value: Parameter value
        """
        mlflow.log_param(key, value)
    
    def log_metrics(self, metrics: Dict, step: Optional[int] = None):
        """
        Log metrics
        
        Args:
            metrics: Dictionary of metrics
            step: Optional step number
        """
        mlflow.log_metrics(metrics, step=step)
    
    def log_model(self, model, artifact_path: str = "model"):
        """
        Log model artifact
        
        Args:
            model: Trained model
            artifact_path: Path to save model in MLflow
        """
        mlflow.sklearn.log_model(model, artifact_path)
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        """
        Log a file as artifact
        
        Args:
            local_path: Local file path
            artifact_path: Path in artifact store
        """
        mlflow.log_artifact(local_path, artifact_path)
    
    def log_feature_importance(self, feature_names: list, importances: list):
        """
        Log feature importance
        
        Args:
            feature_names: List of feature names
            importances: List of importance values
        """
        # Log top features as metrics
        top_n = min(10, len(feature_names))
        sorted_indices = sorted(range(len(importances)), 
                               key=lambda i: importances[i], 
                               reverse=True)[:top_n]
        
        for i, idx in enumerate(sorted_indices):
            mlflow.log_metric(f"feature_importance_{i+1}", importances[idx])
            mlflow.log_param(f"top_feature_{i+1}", feature_names[idx])
    
    def register_model(
        self,
        model,
        model_name: str = "fraud-detection-model",
        version: Optional[str] = None
    ) -> str:
        """
        Register model in MLflow Model Registry
        
        Args:
            model: Trained model
            model_name: Name for the registered model
            version: Optional version string
            
        Returns:
            Model version
        """
        # Log model in current run
        mlflow.sklearn.log_model(model, "model")
        
        # Register model
        model_uri = f"runs:/{self.current_run.info.run_id}/model"
        mv = mlflow.register_model(model_uri, model_name)
        
        print(f"Model registered: {mv.name} v{mv.version}")
        return mv.version


def get_mlflow_tracker(experiment_name: str = "fraud-detection") -> MLflowTracker:
    """Get or create MLflow tracker instance"""
    return MLflowTracker(experiment_name)

