import importlib, os, json
from source.ModelManager.faceModel import FaceModel
from source.configManager import get_config

class ModelFactory:
    def __init__(self, config_path="./config/config.json"):
        self.config = get_config()

    def load_model(self):
        # model_path = self.config.getModelPath()

        # module = self.config.get("symbol_recognition", "module")
        # class_name = self.config.get("symbol_recognition", "module_class_name")

        module = "source.ModelManager.deepFace"
        class_name = "DeepFaceModel"

        module = importlib.import_module(module)
        model_class = getattr(module, class_name)

        if not issubclass(model_class, FaceModel):
            raise TypeError(f"{class_name} must inherit from FaceModel")

        model = model_class()
        model.loadModel()
        return model
    
    # def getClassNameWithID(self, id):
    #     """Get the class name with the ID

    #     Args:
    #         id (int): class ID

    #     Returns:
    #         str: class name
    #     """

    #     dataset_path = self.config.get("paths", "data", "dataset")
    #     model_dataset = self.config.get("symbol_recognition", "model_dataset")
    #     classes_filename = self.config.get("symbol_recognition", "classes_filename")
    #     classes_path = os.path.join(dataset_path, model_dataset, classes_filename)

    #     # Load the classes from the JSON file
    #     with open(classes_path, 'r') as file:
    #         classes = json.load(file)
        
    #     # Check if the ID exists in the classes
    #     if str(id) in classes:
    #         return classes[str(id)]
    #     else:
    #         raise ValueError(f"ID {id} not found in classes")

