import yaml
import os
import logging

logger = logging.getLogger(__name__)

class ConfigDict(dict):
    """Dictionary that allows attribute-style access and auto-creates nested dicts"""
    def __init__(self, data=None):
        data = data or {}
        # Recursively convert nested dicts to support dot notation
        for key, value in data.items():
            if isinstance(value, dict):
                self[key] = ConfigDict(value)
            elif value is None:
                self[key] = ConfigDict({})
            else:
                self[key] = value

    def __getattr__(self, name):
        # Create missing keys on the fly instead of raising KeyError
        if name not in self:
            self[name] = ConfigDict({})
        return self[name]

    def __setattr__(self, name, value):
        # Enable dot notation for assignment
        self[name] = value

class ConfigLoader:
    """Singleton to load and store configuration from YAML file"""
    _instance = None
    _config = None

    def __new__(cls):
        # Singleton pattern: single instance across the app
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        # Path relative to this module
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yaml')
        try:
            with open(config_path, 'r') as f:
                data = yaml.safe_load(f)
                self._config = ConfigDict(data)
            logger.info(f"Configuration loaded from {config_path}")
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            # Graceful fallback to empty config
            self._config = ConfigDict({})

    @property
    def config(self):
        return self._config

# Global instance for easy import
# Usage: from config_loader import config
config = ConfigLoader().config