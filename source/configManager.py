import yaml
import os

class Config:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        self._config_data = self._load_config()

    def _load_config(self):
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f) 

    def get(self, *keys):
        """
        Retoune la valeur de la clé spécifiée dans le fichier de configuration.
        Si la clé n'existe pas, une exception KeyError est levée.
        
        Args:
            *keys: Une séquence de clés pour accéder à la valeur souhaitée dans le fichier de configuration.
        Returns:
            La valeur associée à la clé spécifiée.
        """
        value = self._config_data
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                raise KeyError(f"Key {key} not found in config data.")
        return value
    
    def getModelPath(self):
        """Return the path of the selected model"""
        models_path = self.get("paths", "data", "models")
        model_dataset = self.get("symbol_recognition", "model_dataset")
        model_type = self.get("symbol_recognition", "model_type")
        model_file_name = self.get("symbol_recognition", "model_filename")
        model_path = os.path.join(models_path, model_dataset, model_type, model_file_name)

        return model_path


_config_instance = None

def get_config():
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance