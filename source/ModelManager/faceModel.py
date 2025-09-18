from abc import ABC, abstractmethod

# Importing lib using in debug
import numpy as np

class FaceModel(ABC):
    """Abstract class for character model, every model must inherit from this class
    """

    @abstractmethod
    def loadModel(self):
        """Load the model
        """
        pass

    def predict(self, matrice, **kwargs):
        """Predict the label of a picture

        Args:
            matrice (array) | matriceList (array): (32, 32) | (n, 32, 32)
        """
        pass

    def get_emotion_prediction(self, matrice, **kwargs):
        """Get the emotion prediction
        """

        result = self.predict(matrice, **kwargs)
        emotion = result[0]['dominant_emotion']
        return emotion

    def evaluate(self, X_test, y_test):
        """Evaluate the model

        Args:
            X_test (array): test set
            y_test (array): test labels
        """
        y_pred = self.predict(X_test)
        return np.mean(y_pred == y_test)

        