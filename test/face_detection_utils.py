"""
Utilitaires pour la détection de visages avec le modèle PyTorch custom
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np
from PIL import Image

# --- ARCHITECTURE DU MODÈLE (identique à train_model.py) ---
class SimpleFaceDetector(nn.Module):
    def __init__(self, num_boxes=50):
        super(SimpleFaceDetector, self).__init__()
        self.num_boxes = num_boxes
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        self.detection_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_boxes * 5)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.detection_head(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = x.view(-1, self.num_boxes, 5)
        
        x[:, :, 0] = torch.sigmoid(x[:, :, 0])
        x[:, :, 1:] = torch.sigmoid(x[:, :, 1:])
        
        return x


# --- CHARGEMENT DU MODÈLE ---
def load_face_detector(model_path='face_detector.pth'):
    """
    Charge le modèle de détection de visages custom.
    
    Args:
        model_path: Chemin vers le fichier .pth
    
    Returns:
        model: Modèle chargé en mode évaluation
        device: Device utilisé (cuda ou cpu)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Charger le checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Créer et charger le modèle
    model = SimpleFaceDetector(num_boxes=50).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Face detector loaded on {device}")
    
    return model, device


# --- NMS (Non-Maximum Suppression) ---
def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """Supprime les détections redondantes."""
    if len(boxes) == 0:
        return []
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    
    areas = boxes[:, 2] * boxes[:, 3]
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


# --- DÉTECTION DE VISAGES ---
def detect_faces_custom(frame, model, device, conf_threshold=0.5, nms_threshold=0.5, image_size=416):
    """
    Détecte les visages dans une frame avec le modèle custom.
    
    Args:
        frame: Image OpenCV (BGR)
        model: Modèle PyTorch chargé
        device: Device (cuda ou cpu)
        conf_threshold: Seuil de confiance minimum (0.5 par défaut)
        nms_threshold: Seuil NMS (0.5 par défaut)
        image_size: Taille d'entrée du modèle (416 par défaut)
    
    Returns:
        faces: Liste de tuples (x, y, w, h, confidence)
    """
    # Dimensions originales
    orig_h, orig_w = frame.shape[:2]
    
    # Convertir BGR -> RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    
    # Transformer l'image
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(pil_image).unsqueeze(0).to(device)
    
    # Prédiction
    with torch.no_grad():
        predictions = model(image_tensor)
    
    predictions = predictions[0].cpu().numpy()
    
    # Extraire les détections
    detections = []
    confidences = []
    
    for pred in predictions:
        objectness = pred[0]
        
        if objectness > conf_threshold:
            x_center, y_center, width, height = pred[1:]
            
            # Convertir en coordonnées absolues
            x = int((x_center - width/2) * orig_w)
            y = int((y_center - height/2) * orig_h)
            w = int(width * orig_w)
            h = int(height * orig_h)
            
            # Clipping
            x = max(0, min(x, orig_w))
            y = max(0, min(y, orig_h))
            w = max(0, min(w, orig_w - x))
            h = max(0, min(h, orig_h - y))
            
            # Filtrer les boxes trop petites
            if w > 20 and h > 20:
                detections.append([x, y, w, h])
                confidences.append(float(objectness))
    
    # Appliquer NMS
    if len(detections) > 0:
        keep_indices = non_max_suppression(detections, confidences, nms_threshold)
        faces = [(detections[i][0], detections[i][1], detections[i][2], detections[i][3], confidences[i]) 
                 for i in keep_indices]
    else:
        faces = []
    
    return faces


# --- EXTRACTION DE LA RÉGION DU VISAGE ---
def extract_face_region(frame, x, y, w, h, target_size=(224, 224)):
    """
    Extrait et redimensionne une région de visage.
    
    Args:
        frame: Image OpenCV
        x, y, w, h: Coordonnées de la bounding box
        target_size: Taille de sortie (224, 224 pour le modèle d'émotion)
    
    Returns:
        face_resized: Région du visage redimensionnée
    """
    # Extraire la région
    face_roi = frame[y:y+h, x:x+w]
    
    # Vérifier que la région n'est pas vide
    if face_roi.size == 0:
        return None
    
    # Redimensionner
    face_resized = cv2.resize(face_roi, target_size)
    
    return face_resized
