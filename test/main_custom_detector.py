"""
Programme de détection d'émotions avec le modèle PyTorch custom
"""
import cv2
from emotion_utils import load_emotion_model, detect_emotion, display_result
from face_detection_utils import load_face_detector, detect_faces_custom, extract_face_region
import os


def main():
    """Fonction principale qui lance le programme de détection d'émotions"""
    
    print("="*60)
    print("DEMARRAGE DU SYSTEME DE DETECTION")
    print("="*60)
    
    # Initialisation des modèles
    print("\nChargement des modeles...")
    
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cascade_path = os.path.join(script_dir, 'face_detector.pth')
    
    
    
    # 1. Charger le modèle de détection de visages (VOTRE MODÈLE)
    face_model, device = load_face_detector(cascade_path)
    
    # 2. Charger le modèle de détection d'émotions
    emotion_processor, emotion_model = load_emotion_model()
    
    # 3. Initialiser la webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Erreur : Impossible d'acceder a la webcam !")
        return
    
    print("Tous les modeles sont charges !")
    print("\n" + "="*60)
    print("WEBCAM ACTIVEE")
    print("="*60)
    print("Appuyez sur 'q' pour quitter")
    print("Appuyez sur 't' pour ajuster le seuil de detection")
    print("="*60 + "\n")
    
    # Paramètres ajustables
    conf_threshold = 0.5  # Seuil de confiance pour la détection
    
    # Boucle principale
    frame_count = 0
    
    while True:
        # Capturer la frame de la webcam
        ret, frame = cap.read()
        if not ret:
            print("Erreur de capture de frame")
            break
        
        frame_count += 1
        
        # Détecter les visages avec VOTRE MODÈLE CUSTOM
        faces = detect_faces_custom(
            frame, 
            face_model, 
            device, 
            conf_threshold=conf_threshold,
            nms_threshold=0.5
        )
        
        # Traiter chaque visage détecté
        for face_data in faces:
            x, y, w, h, confidence = face_data
            
            # Extraire et redimensionner la région du visage
            face_resized = extract_face_region(frame, x, y, w, h, target_size=(224, 224))
            
            if face_resized is not None:
                # Prédire l'émotion
                emotion, emotion_conf = detect_emotion(face_resized, emotion_processor, emotion_model)
                
                # Afficher le résultat
                display_result(frame, x, y, w, h, emotion, emotion_conf)
                
                # Afficher aussi la confiance de détection du visage
                cv2.putText(frame, f"Det: {confidence*100:.0f}%", (x, y+h+20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Afficher les informations globales
        info_y = 30
        cv2.putText(frame, f"Faces: {len(faces)}", (10, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Threshold: {conf_threshold:.2f}", (10, info_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Device: {device}", (10, info_y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Afficher la frame
        cv2.imshow('Emotion Detection - Custom Model', frame)
        
        # Gestion des touches
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nArret du programme...")
            break
        elif key == ord('t'):
            # Augmenter le seuil
            conf_threshold = min(0.9, conf_threshold + 0.1)
            print(f"Seuil ajuste : {conf_threshold:.2f}")
        elif key == ord('r'):
            # Diminuer le seuil
            conf_threshold = max(0.1, conf_threshold - 0.1)
            print(f"Seuil ajuste : {conf_threshold:.2f}")
    
    # Nettoyage
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("Programme termine")
    print(f"{frame_count} frames traitees")
    print("="*60)


if __name__ == "__main__":
    main()
