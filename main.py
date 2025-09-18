from source import app

from source.ModelFactory import ModelFactory
ModelFactory = ModelFactory()
model = ModelFactory.load_model()

app = app.App(model)
app.run()