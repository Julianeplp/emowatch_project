import os
import json
import hashlib
import joblib

class ModelSaver:
    def __init__(self, models_dir, registry_file):
        self.models_dir = models_dir
        self.registry_file = registry_file
        os.makedirs(self.models_dir, exist_ok=True)
        if not os.path.exists(self.registry_file):
            with open(self.registry_file, "w") as f:
                json.dump({}, f)

    def _params_hash(self, params):
        params_str = json.dumps(params, sort_keys=True)
        return hashlib.md5(params_str.encode()).hexdigest()

    def save_model(self, model, params, label_mapping, accuracy_score):
        model_hash = self._params_hash(params)
        # Check if model with same params already exists
        with open(self.registry_file, "r") as f:
            registry = json.load(f)
            if model_hash in registry:
                print("Model with these parameters already exists.")
                return os.path.join(self.models_dir, registry[model_hash]["file"])
        model_filename = f"model_{model_hash}.joblib"
        model_path = os.path.join(self.models_dir, model_filename)
        joblib.dump(model, model_path)
        # Update registry
        with open(self.registry_file, "r") as f:
            registry = json.load(f)
        registry[model_hash] = {
            "params": params,
            "label_mapping": label_mapping,
            "file": model_filename,
            "accuracy": accuracy_score
        }
        with open(self.registry_file, "w") as f:
            json.dump(registry, f, indent=2)
        return model_path

    def get_model_path(self, params):
        model_hash = self._params_hash(params)
        with open(self.registry_file, "r") as f:
            registry = json.load(f)
        entry = registry.get(model_hash)
        if entry:
            return os.path.join(self.models_dir, entry["file"])
        return None

    def load_model(self, params):
        model_path = self.get_model_path(params)
        if model_path and os.path.exists(model_path):
            return joblib.load(model_path)
        return None
    
    def _combined_score(self, accuracy_dict):
        return sum(accuracy_dict.values()) / len(accuracy_dict)

    def get_best_model(self):
        with open(self.registry_file, "r") as f:
            registry = json.load(f)
        if not registry:
            return None
        best_model_id, best_model_data = max(
            registry.items(),
            key=lambda item: self._combined_score(item[1]["accuracy"])
        )
        model_path = os.path.join(self.models_dir, best_model_data["file"])
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            return model
        return None
    
        
