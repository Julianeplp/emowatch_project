import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image


def load_emotion_model(model_name="dima806/facial_emotions_image_detection"):
    """Load the emotion detection model"""
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()
    return processor, model


def detect_emotion(face_image, processor, model):
    """Detect emotion from a face image"""
    try:
        # Convert and process image
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(face_rgb)
        inputs = processor(images=pil_image, return_tensors="pt")
        
        # Prediction
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        
        # Result
        predicted_idx = probabilities.argmax().item()
        emotion = model.config.id2label[predicted_idx]
        confidence = probabilities[predicted_idx].item() * 100
        
        return emotion, confidence
    
    except Exception as e:
        print(f"Error: {e}")
        return "error", 0.0


def display_result(frame, x, y, w, h, emotion, confidence):
    """Display rectangle and information on frame"""
    # Color based on confidence
    color = (0, 255, 0) if confidence > 70 else (0, 165, 255)
    
    # Rectangle
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    
    # Text
    cv2.putText(frame, emotion, (x, y - 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"{confidence:.1f}%", (x, y - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)