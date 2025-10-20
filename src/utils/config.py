"""
Configuration utilities for loading and managing YAML configs.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from: {config_path}")
    
    return config


def save_config(config: Dict[str, Any], save_path: str):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        save_path: Path to save config
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Saved config to: {save_path}")


def merge_args_with_config(args, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge command-line arguments with config file.
    
    Args:
        args: Argparse namespace
        config: Configuration dictionary
        
    Returns:
        Updated configuration dictionary
    """
    # Override config with non-None args
    for key, value in vars(args).items():
        if value is not None:
            # Handle nested keys
            if key in ['batch_size', 'epochs', 'learning_rate']:
                if 'train' not in config:
                    config['train'] = {}
                
                if key == 'learning_rate' and 'optimizer' in config['train']:
                    config['train']['optimizer']['lr'] = value
                else:
                    config['train'][key] = value
            
            elif key in ['work_dir', 'checkpoint_dir', 'log_dir']:
                if 'output' not in config:
                    config['output'] = {}
                config['output'][key] = value
            
            else:
                config[key] = value
    
    return config


def get_config_value(config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
    """
    Get value from nested config using dot notation.
    
    Args:
        config: Configuration dictionary
        key_path: Dot-separated path (e.g., "train.optimizer.lr")
        default: Default value if key not found
        
    Returns:
        Value at key path or default
    """
    keys = key_path.split('.')
    value = config
    
    try:
        for key in keys:
            value = value[key]
        return value
    except (KeyError, TypeError):
        return default


def set_config_value(config: Dict[str, Any], key_path: str, value: Any):
    """
    Set value in nested config using dot notation.
    
    Args:
        config: Configuration dictionary
        key_path: Dot-separated path (e.g., "train.optimizer.lr")
        value: Value to set
    """
    keys = key_path.split('.')
    current = config
    
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    
    current[keys[-1]] = value


class ConfigManager:
    """
    Configuration manager with easy access to nested values.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get value using dot notation."""
        return get_config_value(self.config, key_path, default)
    
    def set(self, key_path: str, value: Any):
        """Set value using dot notation."""
        set_config_value(self.config, key_path, value)
    
    def save(self, save_path: str):
        """Save configuration to file."""
        save_config(self.config, save_path)
    
    def __getitem__(self, key):
        return self.config[key]
    
    def __setitem__(self, key, value):
        self.config[key] = value
