from source.ModelManager.faceModel import FaceModel
from deepface import DeepFace

class DeepFaceModel(FaceModel):
    def loadModel(self):
        pass
    
    def predict(self, matrice, **kwargs):
        if len(matrice.shape) == 3:
            # Single image
            results = DeepFace.analyze(matrice, actions=['emotion'], enforce_detection=False)
            return results
        elif len(matrice.shape) == 4:
            # Batch of images
            emotions = []
            for img in matrice:
                results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
                emotions.append(results)
            return emotions
        else:
            raise ValueError("Input must be a 3D or 4D array")