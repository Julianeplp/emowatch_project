from source import app
import json

from source.ModelFactory import ModelFactory
ModelFactory = ModelFactory()

from source.random_forest.ModelSaver import ModelSaver
model_saver = ModelSaver(models_dir="models", registry_file="models/registry.json")
model = model_saver.get_best_model()

label_mapping = json.load(open("data/dataset/Facial_Emotion/class_names.json"))
label_mapping = {int(k): v for k, v in label_mapping.items()}
print(label_mapping[3])

app = app.App(model, label_mapping)
app.run()