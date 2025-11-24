"""
Model Registry Module
Handles model versioning, metadata storage, and model management
"""

import os
import json
import joblib
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List
import shutil


class ModelRegistry:
    """
    Model registry for versioning and managing trained models
    """
    
    def __init__(self, registry_path: str = "mlops/registry"):
        """
        Initialize model registry
        
        Args:
            registry_path: Path to store registry metadata
        """
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.registry_path / "metadata.json"
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)
        
        # Load existing metadata
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load metadata from file"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {
            "models": {},
            "current_version": None,
            "version_history": []
        }
    
    def _save_metadata(self):
        """Save metadata to file"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def get_next_version(self) -> str:
        """
        Get next version number (semantic versioning: major.minor.patch)
        
        Returns:
            Version string (e.g., "1.0.0")
        """
        if not self.metadata["models"]:
            return "1.0.0"
        
        # Get latest version
        versions = [v["version"] for v in self.metadata["models"].values()]
        latest = max(versions, key=lambda v: tuple(map(int, v.split('.'))))
        
        # Increment patch version
        major, minor, patch = map(int, latest.split('.'))
        return f"{major}.{minor}.{patch + 1}"
    
    def register_model(
        self,
        model,
        metrics: Dict,
        hyperparameters: Dict,
        feature_names: List[str],
        training_data_info: Optional[Dict] = None
    ) -> str:
        """
        Register a new model version
        
        Args:
            model: Trained model object
            metrics: Model performance metrics (roc_auc, accuracy, etc.)
            hyperparameters: Model hyperparameters
            feature_names: List of feature names used
            training_data_info: Information about training data
            
        Returns:
            Version string of registered model
        """
        version = self.get_next_version()
        model_filename = f"fraud_model_v{version}.joblib"
        model_path = self.models_dir / model_filename
        
        # Save model
        joblib.dump(model, model_path)
        print(f"Model saved: {model_path}")
        
        # Create metadata entry
        model_metadata = {
            "version": version,
            "model_path": str(model_path),
            "created_at": datetime.now().isoformat(),
            "metrics": metrics,
            "hyperparameters": hyperparameters,
            "feature_names": feature_names,
            "training_data_info": training_data_info or {},
            "status": "staging",  # staging, production, archived
            "description": ""
        }
        
        # Update registry
        self.metadata["models"][version] = model_metadata
        self.metadata["version_history"].append({
            "version": version,
            "created_at": model_metadata["created_at"],
            "status": "staging"
        })
        
        # Save metadata
        self._save_metadata()
        
        print(f"Model registered: v{version}")
        return version
    
    def promote_to_production(self, version: str) -> bool:
        """
        Promote a model version to production
        
        Args:
            version: Model version to promote
            
        Returns:
            True if successful, False otherwise
        """
        if version not in self.metadata["models"]:
            print(f"Error: Version {version} not found")
            return False
        
        # Archive current production model
        if self.metadata["current_version"]:
            old_version = self.metadata["current_version"]
            if old_version in self.metadata["models"]:
                self.metadata["models"][old_version]["status"] = "archived"
        
        # Promote new model
        self.metadata["models"][version]["status"] = "production"
        self.metadata["current_version"] = version
        
        # Create symlink/copy to current model
        model_path = Path(self.metadata["models"][version]["model_path"])
        current_model_path = self.models_dir / "fraud_model.joblib"
        
        # Copy model to current location
        shutil.copy2(model_path, current_model_path)
        print(f"Model v{version} promoted to production")
        print(f"Current model: {current_model_path}")
        
        self._save_metadata()
        return True
    
    def get_model_info(self, version: Optional[str] = None) -> Dict:
        """
        Get information about a model version
        
        Args:
            version: Model version (if None, returns current production model)
            
        Returns:
            Model metadata dictionary
        """
        if version is None:
            version = self.metadata["current_version"]
            if version is None:
                return {}
        
        return self.metadata["models"].get(version, {})
    
    def list_models(self) -> List[Dict]:
        """
        List all registered models
        
        Returns:
            List of model metadata dictionaries
        """
        return list(self.metadata["models"].values())
    
    def get_current_version(self) -> Optional[str]:
        """Get current production model version"""
        return self.metadata["current_version"]
    
    def rollback_to_version(self, version: str) -> bool:
        """
        Rollback to a previous model version
        
        Args:
            version: Version to rollback to
            
        Returns:
            True if successful
        """
        return self.promote_to_production(version)


def get_model_registry(registry_path: str = "mlops/registry") -> ModelRegistry:
    """
    Get or create model registry instance
    
    Args:
        registry_path: Path to store registry metadata
        
    Returns:
        ModelRegistry instance
    """
    return ModelRegistry(registry_path=registry_path)

