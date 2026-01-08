import yaml
import os
import logging

logger = logging.getLogger(__name__)

class ConfigDict(dict):
    """
    Dictionnaire qui permet l'accès aux clés comme des attributs.
    Ex: config.debug.video au lieu de config['debug']['video']
    """
    def __init__(self, data=None):
        if data is None:
            data = {}
        for key, value in data.items():
            if isinstance(value, dict):
                self[key] = ConfigDict(value)
            else:
                self[key] = value

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(f"'ConfigDict' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        self[name] = value

class ConfigLoader:
    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yaml')
        try:
            with open(config_path, 'r') as f:
                data = yaml.safe_load(f)
                self._config = ConfigDict(data)
            logger.info(f"Configuration chargée depuis {config_path}")
        except Exception as e:
            logger.error(f"Erreur lors du chargement de la configuration: {e}")
            # Fallback vide ou défauts
            self._config = ConfigDict({})

    @property
    def config(self):
        return self._config

# Instance globale facile à importer
# Usage: from config_loader import config
config = ConfigLoader().config
