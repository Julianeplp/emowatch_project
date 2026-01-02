import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
from PIL import Image

MODEL_PATH = "best_efficientnet_rafdb.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMOTION_LABELS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'anger', 'neutral']

print(f"Utilisation du device: {DEVICE}")



def load_model(model_path):
    """
    Charge le modèle avec les poids entraînés
    """
    # charge larchitecture, mais sans les poids
    model = models.efficientnet_b0(weights=None)
    
    # modifie la sortie de larchitecture de base
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(num_features, 7)
    )
    
    # charge les poids entraînés
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    print("modele charge ")
    return model

# transformations appliquees aux images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])



face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces(frame):
    """
    detecte les visages dans l'image avec openCV
    retourne: liste de rectangles (x, y, w, h)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100) 
    )
    return faces


def predict_emotion(face_img, model):
    """
    Prédit l'émotion à partir d'une image de visage
    
    Args:
        face_img: Image BGR d'OpenCV
        model: Modèle PyTorch
        
    Returns:
        emotion_probs: dict {emotion: probability_percentage}
    """
    # Conversion BGR (OpenCV) vers RGB (PIL/PyTorch)
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    
    # Conversion en PIL Image
    pil_image = Image.fromarray(face_rgb)
    
    # Application des transformations
    input_tensor = transform(pil_image).unsqueeze(0)  # Ajoute la dimension batch au debut (1)
    input_tensor = input_tensor.to(DEVICE)
    
    # Prédiction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # extraire les probabilites
        probs = probabilities[0].cpu().numpy()
        
        # cree un dictionnaire avec les emotions et leurs probabilites
        emotion_probs = {
            emotion: float(prob * 100) 
            for emotion, prob in zip(EMOTION_LABELS, probs)
        }
        
    
    print(emotion_probs)
    print(max(emotion_probs))
    return emotion_probs






def main():
    model = load_model(MODEL_PATH)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Erreur: Impossible d'ouvrir la webcam")
        return
    
    print("\nWebcam ouverte - Appuyez sur 'q' pour quitter\n")
    
    COLORS = {
        'anger': (0, 0, 255),      # Rouge
        'disgust': (0, 128, 0),    # Vert foncé
        'fear': (128, 0, 128),     # Violet
        'happy': (0, 255, 255),    # Jaune
        'neutral': (200, 200, 200),# Gris
        'sad': (255, 0, 0),        # Bleu
        'surprise': (0, 165, 255)  # Orange
    }
    
    frame_count = 0
    
    # Initialiser les variables pour stocker l'emotion courante
    current_emotion = "neutral"
    current_confidence = 0.0
    current_probs = {}
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Erreur de lecture de la webcam")
            break
        
        frame_count += 1
        
        faces = detect_faces(frame)
        
        # Pour chaque visage détecté
        for (x, y, w, h) in faces:
            margin = 20
            y1 = max(0, y - margin)
            y2 = min(frame.shape[0], y + h + margin)
            x1 = max(0, x - margin)
            x2 = min(frame.shape[1], x + w + margin)
            
            face_img = frame[y1:y2, x1:x2]
            
            # Prédire l'émotion (seulement toutes les 3 frames pour fluidité)
            if frame_count % 3 == 0 and face_img.size > 0:
                emotion_probs = predict_emotion(face_img, model)                
                emotion = max(emotion_probs, key = emotion_probs.get)
                confidence = emotion_probs[emotion]
                
                # Stocker pour affichage
                current_emotion = emotion
                current_confidence = confidence
                current_probs = emotion_probs
                
                # Afficher toutes les probabilités dans la console
                print("\n=== Probabilités des émotions ===")
                # Trier par probabilité décroissante
                sorted_probs = sorted(emotion_probs.items(), key=lambda x: x[1], reverse=True)
                for emo, prob in sorted_probs:
                    print(f"{emo:10s}: {prob:5.2f}%")
            
            # Dessiner le rectangle autour du visage
            color = COLORS.get(current_emotion, (255, 255, 255))
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Afficher l'émotion principale et la confiance
            label = f"{current_emotion.upper()}: {current_confidence:.1f}%"
            
            # Background pour meilleure lisibilité
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (x, y - 35), (x + label_w + 10, y), color, -1)
            
            # Texte
            cv2.putText(frame, label, (x + 5, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Afficher les 3 émotions les plus probables sur le côté du visage
            if current_probs:
                sorted_probs = sorted(current_probs.items(), key=lambda x: x[1], reverse=True)[:3]
                y_offset = y + h + 25
                for i, (emo, prob) in enumerate(sorted_probs):
                    prob_text = f"{emo}: {prob:.1f}%"
                    cv2.putText(frame, prob_text, (x, y_offset + i*20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Afficher le nombre de visages détectés
        info_text = f"Visages detectes: {len(faces)} | FPS: ~{int(cap.get(cv2.CAP_PROP_FPS))}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Afficher la frame
        cv2.imshow('Detection Emotions - Appuyez sur Q pour quitter', frame)
        
        # Quitter si 'q' est pressé
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Libérer les ressources
    cap.release()
    cv2.destroyAllWindows()
    print("\nProgramme termine proprement")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterruption par l'utilisateur")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\nErreur: {e}")
        import traceback
        traceback.print_exc()