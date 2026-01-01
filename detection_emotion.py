import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
from PIL import Image
import numpy as np

MODEL_PATH = "best_efficientnet_rafdb.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#dans lordre du modele 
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
        scaleFactor=1.3,
        minNeighbors=7,
        minSize=(100, 100) 
    )

    if len(faces) == 0:
        return np.array([])

    return np.array([max(faces, key=lambda face: face[2] * face[3])])

def just_the_face(x, y, w, h, frame):
    margin = int(w * 0.15)
    y1 = max(0, y - margin)
    y2 = min(frame.shape[0], y + h + margin)
    x1 = max(0, x - margin)
    x2 = min(frame.shape[1], x + w + margin)
    
    return frame[y1:y2, x1:x2]



def predict_emotion(face_img, model):
    """
    Prédit l'émotion à partir d'une image de visage
    
    variables:
        face_img: Image BGR d'OpenCV
        model: Modèle PyTorch
        
    retourne:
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
    return emotion_probs

def emotion_max(probs):
    emotion = max(probs, key = probs.get)
    confidence = probs[emotion]
    return emotion, confidence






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
    
    current_emotion = "neutral"
    current_confidence = 0.0
    x, y, w, h = 0, 0, 0, 0 
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Erreur de lecture de la webcam")
            break
        
        frame_count += 1
        
        faces_detected = detect_faces(frame)
        
        if len(faces_detected) > 0:
            (x, y, w, h) = faces_detected[0]
            
            if frame_count % 3 == 0:
            
                face_img = just_the_face(x, y, w, h, frame)
                
                if face_img.size > 0:
                    emotion_probs = predict_emotion(face_img, model)  
                    emotion, confidence = emotion_max(emotion_probs)              
                    
                    current_emotion = emotion
                    current_confidence = confidence
                    
                    print(emotion_probs)
                    print(f"{emotion}: {confidence}% \n")


            color = COLORS.get(current_emotion, (255, 255, 255))
            
            # Dessiner le rectangle autour du visage
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Afficher l'émotion
            label = f"{current_emotion.upper()}: {current_confidence:.1f}%"
            
            # Background pour le texte
            (label_w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (x, y - 35), (x + label_w + 10, y), color, -1)
            
            # Texte
            cv2.putText(frame, label, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Detection Emotions - Appuyez sur Q pour quitter', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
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