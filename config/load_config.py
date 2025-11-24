"""
Configuration Loader
Loads and manages configuration from YAML files
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigLoader:
    """
    Configuration loader for YAML config files
    """
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize config loader
        
        Args:
            config_dir: Directory containing config files
        """
        self.config_dir = Path(config_dir)
        self.configs = {}
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """
        Load a configuration file
        
        Args:
            config_name: Name of config file (without .yaml extension)
            
        Returns:
            Configuration dictionary
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Replace environment variables
        config = self._replace_env_vars(config)
        
        self.configs[config_name] = config
        return config
    
    def _replace_env_vars(self, config: Any) -> Any:
        """
        Recursively replace environment variable placeholders
        
        Args:
            config: Configuration object
            
        Returns:
            Configuration with env vars replaced
        """
        if isinstance(config, dict):
            return {k: self._replace_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._replace_env_vars(item) for item in config]
        elif isinstance(config, str) and config.startswith("${") and config.endswith("}"):
            # Format: ${ENV_VAR_NAME}
            env_var = config[2:-1]
            return os.getenv(env_var, config)
        else:
            return config
    
    def get(self, config_name: str, key_path: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot notation
        
        Args:
            config_name: Name of config file
            key_path: Dot-separated path to value (e.g., "model.parameters.n_estimators")
            default: Default value if not found
            
        Returns:
            Configuration value
        """
        if config_name not in self.configs:
            self.load_config(config_name)
        
        config = self.configs[config_name]
        keys = key_path.split('.')
        
        value = config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def load_all(self) -> Dict[str, Dict]:
        """
        Load all configuration files in config directory
        
        Returns:
            Dictionary of all configs
        """
        config_files = list(self.config_dir.glob("*.yaml"))
        
        for config_file in config_files:
            config_name = config_file.stem
            self.load_config(config_name)
        
        return self.configs


# Global config loader instance
_config_loader = None

def get_config(config_name: str = "training_config") -> Dict[str, Any]:
    """
    Get configuration (convenience function)
    
    Args:
        config_name: Name of config file
        
    Returns:
        Configuration dictionary
    """
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader()
    return _config_loader.load_config(config_name)

def get_config_value(config_name: str, key_path: str, default: Any = None) -> Any:
    """
    Get a configuration value (convenience function)
    
    Args:
        config_name: Name of config file
        key_path: Dot-separated path to value
        default: Default value if not found
        
    Returns:
        Configuration value
    """
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader()
    return _config_loader.get(config_name, key_path, default)

