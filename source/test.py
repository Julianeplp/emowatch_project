import cv2
import mlflow
import numpy as np
import os

# Supposons que vos émotions sont ces labels
EMOTIONS = ['Colere', 'Degout', 'Peur', 'Joie', 'Tristesse', 'Surprise', 'Neutre']

class EmotionRecognizer:
    
    def __init__(self, model_path=None, mlflow_experiment_name=None):
        """
        Initialise le reconnaisseur.
        - Si 'model_path' est donné, charge ce fichier modèle.
        - Si 'mlflow_experiment_name' est donné, charge le meilleur modèle de cette expérience.
        - Si rien n'est donné, tente de charger le meilleur modèle de l'expérience par défaut.
        """
        self.model = self.load_model(model_path, mlflow_experiment_name)
        
        # Charger un détecteur de visage (ex: Haar Cascade d'OpenCV)
        # Vous devriez télécharger ce fichier XML depuis le repo d'OpenCV
        self.face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def load_model(self, model_path, experiment_name):
        """
        Logique de chargement du modèle.
        """
        model_uri = ""
        if model_path:
            # Option 1: Chemin de fichier direct
            print(f"Chargement du modèle depuis le chemin : {model_path}")
            model_uri = model_path
            # Note : MLflow peut aussi charger des modèles locaux !
            # return mlflow.pyfunc.load_model(model_uri) 
            # Ou, si c'est un .h5 Keras standard :
            # from tensorflow.keras.models import load_model
            # return load_model(model_uri)

        elif experiment_name or "MLFLOW_TRACKING_URI" in os.environ:
            # Option 2: Charger le meilleur modèle via MLflow
            if not experiment_name:
                experiment_name = "default_emotion_experiment" # Mettez votre nom d'expérience
            
            print(f"Recherche du meilleur modèle dans l'expérience MLflow : '{experiment_name}'")
            try:
                # Cherche la meilleure "run" basée sur la métrique 'val_accuracy'
                best_run = mlflow.search_runs(
                    experiment_names=[experiment_name],
                    order_by=["metrics.val_accuracy DESC"], # Important !
                    max_results=1
                ).iloc[0]
                
                run_id = best_run["run_id"]
                # Le chemin du modèle est stocké dans les "artifacts"
                # "model" est le nom que vous lui avez donné lors de mlflow.log_model()
                model_uri = f"runs:/{run_id}/model" 
                print(f"Chargement du meilleur modèle (Run ID: {run_id}) depuis URI: {model_uri}")
                return mlflow.pyfunc.load_model(model_uri)

            except Exception as e:
                print(f"Erreur lors du chargement via MLflow : {e}")
                print("Veuillez vérifier que MLflow est configuré et que l'expérience existe.")
                return None
        
        else:
            print("Aucun chemin de modèle ni configuration MLflow fournis.")
            return None

    def preprocess_face(self, face_image):
        """
        Prétraite l'image du visage pour qu'elle corresponde à l'entrée du modèle.
        (Ceci est un EXEMPLE, à adapter à VOTRE modèle)
        """
        # Ex: Le modèle attend du 48x48 en niveaux de gris
        face_gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (48, 48))
        
        # Normaliser et ajouter la dimension du batch
        face_processed = face_resized.astype('float32') / 255.0
        face_processed = np.expand_dims(face_processed, axis=0) # (1, 48, 48)
        face_processed = np.expand_dims(face_processed, axis=-1) # (1, 48, 48, 1)
        return face_processed

    def start_webcam_stream(self):
        """
        Lance la boucle principale pour la reconnaissance en temps réel.
        """
        if not self.model:
            print("Erreur : Modèle non chargé. Arrêt.")
            return

        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convertir en niveaux de gris pour la détection de visage
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Détecter les visages
            faces = self.face_detector.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            for (x, y, w, h) in faces:
                # Extraire le visage (Region of Interest)
                roi = frame[y:y+h, x:x+w]
                
                # Prétraiter le visage
                processed_face = self.preprocess_face(roi)
                
                # *** FAIRE LA PRÉDICTION ***
                # La sortie dépend de 'mlflow.pyfunc.load_model' (souvent un DataFrame)
                # ou de Keras (un array numpy)
                prediction = self.model.predict(processed_face)
                
                # Si 'prediction' est un DataFrame (pyfunc)
                # emotion_label = prediction.columns[np.argmax(prediction.values)]
                
                # Si 'prediction' est un array numpy (Keras)
                emotion_index = np.argmax(prediction[0])
                emotion_label = EMOTIONS[emotion_index]
                
                # Dessiner le résultat
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                            0.9, (0, 255, 0), 2)

            cv2.imshow("Ma Reconnaissance d'Émotions", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

# --- Comment l'utiliser ---

if __name__ == "__main__":
    # Scénario 1 : Laisser MLflow trouver le meilleur modèle
    # (Assurez-vous que votre MLFLOW_TRACKING_URI est défini en variable d'env.)
    # ou que vous avez un dossier 'mlruns' localement.
    
    # print("Lancement avec le meilleur modèle de MLflow...")
    # recognizer_mlflow = EmotionRecognizer(mlflow_experiment_name="mon_exp_emotions")
    # recognizer_mlflow.start_webcam_stream()

    # Scénario 2 : Spécifier un fichier modèle
    
    # print("Lancement avec un fichier modèle spécifique...")
    # recognizer_local = EmotionRecognizer(model_path="models/mon_modele_v3.h5")
    # recognizer_local.start_webcam_stream()
    
    # Scénario 3 : Utiliser la solution "tout-fait" (plus simple)
    print("Démonstration de DeepFace (plus simple)...")
    # (Copiez le code de la Solution 1 ici pour le lancer)